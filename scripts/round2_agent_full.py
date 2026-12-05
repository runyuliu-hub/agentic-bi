#!/usr/bin/env python3
"""Run A4 on frozen Mini-Dev inputs, reusing the A2 and A3 SQL caches."""
import argparse
import fcntl
import json
from pathlib import Path

from round2_agent_probe import score_query, select_candidate
from round2_preflight import MODEL, REVISION, ROOT

from agentic_bi.baseline import (
    BaselineConfig, digest, generate_sql, load_baseline_model, prediction_record, write_jsonl_record,
)
from agentic_bi.bird import load_records
from agentic_bi.finetune import file_digest, write_json

RUNS = ROOT / "results/round2"
A2 = RUNS / "a2_minidev"
A3 = RUNS / "a3_repair"
DATABASE_ROOT = ROOT / "data/bird/raw/mini_dev_complete"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def frozen_sources():
    cfg = read_json(A2 / "generation_manifest.json")
    paths = {
        "inputs": A2 / "inputs.jsonl", "greedy": A2 / "predictions.jsonl",
        "repair": A3 / "repaired_predictions.jsonl",
    }
    for label, run in (("greedy", A2), ("repair", A3)):
        integrity = read_json(run / "evaluation/integrity.json")
        if integrity["unchanged"] is not True:
            raise ValueError(f"Evaluation integrity failed for {label}")
        for key in ("inputs", label):
            path = paths[key]
            if file_digest(path) != integrity["sha256_after"][str(path)]:
                raise ValueError(f"Frozen {key} file differs from evaluated file")
    adapter = Path(cfg["adapter_path"]).resolve(strict=True)
    if (cfg["base_revision"] != REVISION or cfg["do_sample"] is not False
            or file_digest(adapter / "adapter_model.safetensors") != cfg["adapter_sha256"]
            or file_digest(adapter / "adapter_config.json") != cfg["adapter_config_sha256"]):
        raise ValueError("A2 model or adapter does not match frozen configuration")
    inputs, greedy, repair = (load_records(paths[k]) for k in ("inputs", "greedy", "repair"))
    keys = {"sample_id", "question_id", "db_id", "question", "evidence", "database_path",
            "sample_index", "mini_dev_index", "prompt", "prompt_sha256"}
    if any(set(item) != keys or digest(item["prompt"]) != item["prompt_sha256"] for item in inputs):
        raise ValueError("Frozen inputs contain unexpected fields or an invalid prompt hash")
    ids = [[row["sample_id"] for row in rows] for rows in (inputs, greedy, repair)]
    if len(ids[0]) != 500 or len(set(ids[0])) != 500 or not ids[0] == ids[1] == ids[2]:
        raise ValueError("A2 and A3 inputs or caches do not align with 500 questions")
    if any(not (ROOT / item["database_path"]).resolve(strict=True).is_relative_to(DATABASE_ROOT)
           for item in inputs):
        raise ValueError("Unexpected Mini-Dev database path")
    metadata = {
        "input_hashes": {key: file_digest(path) for key, path in paths.items()},
        "adapter_sha256": cfg["adapter_sha256"], "adapter_config_sha256": cfg["adapter_config_sha256"],
        "base_revision": REVISION, "context_limit": cfg["context_limit"],
        "max_new_tokens": cfg["max_new_tokens"], "seed": cfg["seed"],
        "candidate_count": 4, "temperature": 0.6, "top_p": 0.9,
        "lineage_zero": "A2 greedy with executable A3 repair as fallback on execution failure",
        "selector": "guarded distinct SQL consensus",
        "code_hashes": {str(path.relative_to(ROOT)): file_digest(path) for path in (
            Path(__file__).resolve(), ROOT / "scripts/round2_agent_probe.py",
            ROOT / "scripts/round2_candidate_result.py", ROOT / "src/agentic_bi/baseline.py",
            ROOT / "src/agentic_bi/evaluation.py")},
    }
    return inputs, greedy, repair, adapter, metadata


def run(out, inputs, greedy, repaired, adapter, manifest):
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".generation.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_locked(out, inputs, greedy, repaired, adapter, manifest)


def run_locked(out, inputs, greedy, repaired, adapter, manifest):
    from peft import PeftModel

    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        if read_json(manifest_path) != manifest:
            raise ValueError("Cannot resume with changed source files or configuration")
    else:
        write_json(manifest_path, manifest)
    cache = out / "questions"
    cache.mkdir(exist_ok=True)
    runtime = None
    cfg = BaselineConfig(model_id=MODEL, revision=REVISION,
                         context_limit=manifest["context_limit"], seed=manifest["seed"],
                         max_new_tokens=manifest["max_new_tokens"])
    records = []
    for i, (item, first, repair) in enumerate(zip(inputs, greedy, repaired, strict=True), 1):
        path = cache / f"{i:03}.json"
        if path.is_file():
            known = read_json(path)
            if known["sample_id"] != item["sample_id"]:
                raise ValueError("Saved candidate row does not match frozen question order")
            records.append(known)
            continue
        if runtime is None:
            print(f"Loading adapter; {len(records)}/500 questions already saved", flush=True)
            runtime = load_baseline_model(cfg, allow_gpu=True)
            runtime["model"] = PeftModel.from_pretrained(runtime["model"], str(adapter), is_trainable=False).eval()
        record = answer(item, first, repair, runtime, cfg)
        write_json(path, record)
        records.append(record)
        print(f"[{i}/500] {item['sample_id']} selected {record['selected_source']}", flush=True)
    for name, rows in (("predictions", (r["prediction"] for r in records)), ("candidates", records)):
        temporary = out / f"{name}.jsonl.tmp"
        with temporary.open("w", encoding="utf-8") as stream:
            for row in rows:
                write_jsonl_record(stream, row)
        temporary.replace(out / f"{name}.jsonl")
    write_json(out / "generation_complete.json", {
        "count": len(records), "predictions_sha256": file_digest(out / "predictions.jsonl"),
    })
    print("A4 generation complete: 500/500", flush=True)


def answer(item, first, repair, runtime, cfg):
    db = str((ROOT / item["database_path"]).resolve(strict=True))
    executions = {}

    def execute(row, source, lineage):
        status = row["generation_status"]
        sql = row["predicted_sql"] if status == "generated" else None
        if sql not in executions:
            executions[sql] = score_query(db, sql, DATABASE_ROOT)
        return {"source": source, "lineage": lineage, "sql": sql, "status": status,
                "seconds": row.get("generation_latency_seconds", 0), "execution": executions[sql]}

    original = execute(first, "a2_greedy", 0)
    fallback = None
    if (original["execution"]["state"] in {"error", "timeout"}
            and repair["predicted_sql"] != first["predicted_sql"]):
        fallback = execute(repair, "a3_repair", 0)
    baseline = fallback if fallback and fallback["execution"]["state"] in {"complete", "incomplete"} else original
    candidates = [baseline]
    for lineage in range(1, 4):
        seed = int(digest([cfg.seed, item["sample_id"], lineage])[:8], 16)
        row = generate_sql(item, runtime, sample_seed=seed)
        if row["generation_status"] in {"generation_error", "context_exceeded"}:
            raise RuntimeError(row["error_message"])
        candidates.append(execute(row, f"sample_{lineage}", lineage))
    chosen = candidates[select_candidate(candidates)]
    prediction = prediction_record(item, cfg)
    prediction.update({
        "predicted_sql": chosen["sql"], "generation_status": chosen["status"],
        "generation_latency_seconds": sum(candidate["seconds"] for candidate in candidates[1:]),
    })
    return {"sample_id": item["sample_id"], "a2": original, "a3_fallback": fallback,
            "candidates": candidates, "selected_source": chosen["source"], "prediction": prediction}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true", help="Verify frozen files without using the GPU")
    args = parser.parse_args()
    if not args.check and args.output is None:
        parser.error("--output is required when generating")
    sources = frozen_sources()
    print("Verified frozen A2 and A3 SQL for all 500 questions.", flush=True)
    if not args.check:
        run(args.output, *sources)
