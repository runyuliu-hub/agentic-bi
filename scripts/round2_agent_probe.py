#!/usr/bin/env python3
"""Test candidate selection on held-out training databases before running Mini-Dev."""
import argparse
import json
import os
import re
import subprocess
from collections import defaultdict
from pathlib import Path

from round2_preflight import DATABASES, MODEL, RESPONSE_RESERVE, REVISION, ROOT, read_inputs
from round2_train import validation_probe

from agentic_bi.baseline import BaselineConfig, digest, generate_sql, load_baseline_model, write_jsonl_record
from agentic_bi.finetune import file_digest, write_json

CAP = 3072
SCORER_ENV = os.environ | {"PYTHONPATH": str(ROOT / "src")}


def score_query(db_path, sql, database_root=DATABASES):
    if not sql:
        return {"state": "error", "error": "No SQL candidate"}
    try:
        result = subprocess.run(
            [str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/round2_candidate_result.py"),
             db_path, str(database_root)], input=json.dumps({"sql": sql}),
            capture_output=True, text=True, check=True, timeout=12, env=SCORER_ENV)
    except subprocess.TimeoutExpired:
        return {"state": "timeout"}
    return json.loads(result.stdout)


def select_candidate(candidates):
    """Group candidates by complete result signature; break ties in favor of greedy."""
    greedy = candidates[0]
    votes = defaultdict(list)
    seen = set()
    for index, candidate in enumerate(candidates):
        result = candidate["execution"]
        if result["state"] != "complete":
            continue
        sql = candidate["sql"].strip().rstrip(";").strip()
        fingerprint = tuple(token for token in re.findall(
            r""""(?:""|[^"])*"|'(?:''|[^'])*'|`[^`]*`|\[[^\]]*\]|--[^\n]*|/\*[\s\S]*?\*/|\w+|\S""", sql
        ) if not token.startswith(("--", "/*")))
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        votes[result["signature"]].append(index)
    if not votes:
        return next((i for i, c in enumerate(candidates) if c["execution"]["state"] == "incomplete"), 0)
    ranked = sorted(votes.values(), key=lambda group: (-len(group), group[0]))
    winner = ranked[0]
    greedy_result = greedy["execution"]
    if greedy_result["state"] in {"complete", "incomplete"}:
        if greedy_result["state"] == "incomplete" or 0 in winner:
            return 0
        greedy_votes = votes.get(greedy_result["signature"], [])
        if (len(winner) < 2 or len(winner) <= len(greedy_votes)
                or candidates[winner[0]]["execution"]["empty"]
                or (len(ranked) > 1 and len(winner) == len(ranked[1]))):
            return 0
    return winner[0]


def run(out, count):
    from peft import PeftModel
    from transformers import AutoTokenizer

    out.mkdir(parents=True)
    trained = ROOT / "results/round2/llama_3072_epoch2"
    adapter = Path(json.loads((trained / "best_adapter.json").read_text())["path"])
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    samples, _, _, _ = read_inputs(tokenizer, CAP)
    probe = validation_probe(samples["validation"], count)
    selected_ids = [sample["sample_id"] for sample, _ in probe]
    training_ids = json.loads((trained / "training_manifest.json").read_text())["validation_probe_ids"]
    if selected_ids != training_ids[:count]:
        raise ValueError("Validation probe does not match the recorded held-out split")
    write_json(out / "manifest.json", {
        "split": "held_out_training_databases", "sample_ids": selected_ids, "candidate_count": 4,
        "seed": 42, "temperature": 0.6, "top_p": 0.9, "context_limit": CAP,
        "adapter_sha256": file_digest(adapter / "adapter_model.safetensors"),
        "base_revision": REVISION, "entrypoint_sha256": file_digest(Path(__file__)),
        "candidate_result_sha256": file_digest(ROOT / "scripts/round2_candidate_result.py"),
        "stage": "candidate_selection_only",
    })
    print(f"Loading adapter for {len(probe)} held-out validation questions", flush=True)
    runtime = load_baseline_model(BaselineConfig(
        model_id=MODEL, revision=REVISION, seed=42, context_limit=CAP,
        max_new_tokens=RESPONSE_RESERVE), allow_gpu=True)
    runtime["model"] = PeftModel.from_pretrained(runtime["model"], str(adapter), is_trainable=False).eval()

    predictions = {name: [] for name in ("greedy", "selected")}
    with (out / "candidates.jsonl").open("x", encoding="utf-8") as stream:
        for i, (sample, _) in enumerate(probe):
            item = {key: sample[key] for key in ("sample_id", "db_id", "question", "database_path", "prompt")}
            item.update(question_id=i, sample_index=i, mini_dev_index=i, prompt_sha256=digest(item["prompt"]))
            candidates = []
            cache = {}
            for candidate_index in range(4):
                seed = int(digest([42, item["sample_id"], candidate_index])[:8], 16)
                generated = generate_sql(item, runtime, sample_seed=seed if candidate_index else None)
                status = generated["generation_status"]
                if status in {"context_exceeded", "generation_error"}:
                    raise RuntimeError(generated["error_message"])
                sql = generated["predicted_sql"] if status == "generated" else None
                if sql not in cache:
                    cache[sql] = score_query(item["database_path"], sql)
                candidates.append({
                    "lineage": candidate_index, "sql": sql, "status": status,
                    "seconds": generated["generation_latency_seconds"], "execution": cache[sql],
                })
            chosen = select_candidate(candidates)
            write_jsonl_record(stream, {"sample_id": item["sample_id"], "candidates": candidates, "selected": chosen})
            for label, candidate_index in (("greedy", 0), ("selected", chosen)):
                predictions[label].append({
                    "sample_id": item["sample_id"], "database_path": item["database_path"],
                    "target_sql": sample["target_sql"], "prediction": candidates[candidate_index]["sql"],
                })
            print(f"[{i+1}/{len(probe)}] {item['sample_id']} selected candidate {chosen}", flush=True)
    metrics = {}
    for label, rows in predictions.items():
        path = out / f"{label}_predictions.jsonl"
        with path.open("x", encoding="utf-8") as stream:
            for row in rows:
                write_jsonl_record(stream, row)
        result = subprocess.check_output(
            [str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/round2_validate.py"), str(path)],
            text=True, env=SCORER_ENV)
        metrics[label] = json.loads(result)
    transitions = defaultdict(int)
    for before, after in zip(metrics["greedy"]["rows"], metrics["selected"]["rows"], strict=True):
        if before["sample_id"] != after["sample_id"]:
            raise ValueError("Validation score rows do not align")
        transitions[f"{before['res']}->{after['res']}"] += 1
    summary = {label: {"correct": result["correct"], "count": result["count"]}
               for label, result in metrics.items()}
    summary["paired"] = dict(transitions)
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, choices=(20, 100), default=20)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.output, args.count)
