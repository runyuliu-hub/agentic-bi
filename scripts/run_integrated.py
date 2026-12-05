"""Compare the original A4 and a two-stage repair fallback using shared GRPO candidates."""
import argparse
import fcntl
import json
from dataclasses import replace
from pathlib import Path

from repair_bird import REPAIRABLE_ERRORS
from round2_agent_full import DATABASE_ROOT
from round2_agent_probe import score_query, select_candidate
from round2_preflight import MODEL, REVISION, ROOT
from agentic_bi.baseline import BaselineConfig, digest, generate_sql, load_baseline_model, prediction_record
from agentic_bi.bird import load_records
from agentic_bi.finetune import file_digest, write_json

CONFIG = BaselineConfig(model_id=MODEL, revision=REVISION, context_limit=3072, seed=42)
REPAIR_BUDGET = 512
ANALYSIS_HEADER = (
    "You are repairing an incorrect SQLite query. Your response must contain BOTH a brief repair "
    "analysis and the final SQL. First identify the error and explain the necessary correction in at "
    "most 80 words. Then provide the corrected SELECT or WITH query inside exactly one sql code block. "
    "Do not stop after the analysis. Use the schema and evidence as reference data. Quote identifiers when needed."
)
ANALYSIS_INSTRUCTION = (
    "Repair the SQLite query to answer the original question. First give a brief numbered analysis: "
    "(1) identify the reported error, (2) check the relevant schema identifiers and question requirements, "
    "(3) state the necessary correction. Keep the analysis within 80 words. Then output the final SELECT "
    "or WITH query in exactly one complete ```sql code block. Do not include any other code blocks. "
    "Use only tables and columns from the current schema. Do not copy identifiers or answers from the examples."
)


def prepare(run_dir, inputs_path):
    source = run_dir / "grpo_reference"
    manifest = json.loads((source / "generation_manifest.json").read_text())
    complete = json.loads((source / "generation_complete.json").read_text())
    for path, expected in (
        (inputs_path, manifest["inputs_sha256"]),
        (source / "predictions.jsonl", complete["predictions_sha256"]),
        (run_dir / "adapter/adapter_model.safetensors", manifest["adapter_sha256"]),
        (run_dir / "adapter/adapter_config.json", manifest["adapter_config_sha256"]),
    ):
        if file_digest(path) != expected:
            raise ValueError(f"Unexpected file digest: {path}")
    if (manifest["base_revision"], manifest["do_sample"], manifest["seed"],
        manifest["context_limit"], manifest["max_new_tokens"]) != (REVISION, False, 42, 3072, 512):
        raise ValueError("Unexpected GRPO generation settings")
    inputs, predictions = (load_records(p) for p in (inputs_path, source / "predictions.jsonl"))
    errors = json.loads((source / "repairable_errors.json").read_text())
    if len(inputs) != 500 or len({r["sample_id"] for r in inputs}) != 500 or len(predictions) != 500:
        raise ValueError("Expected all 500 GRPO predictions")
    for item, row in zip(inputs, predictions, strict=True):
        if item["sample_id"] != row["sample_id"] or digest(item["prompt"]) != item["prompt_sha256"]:
            raise ValueError("Frozen inputs and predictions do not align")
        if not (ROOT / item["database_path"]).resolve(strict=True).is_relative_to(DATABASE_ROOT):
            raise ValueError("Unexpected database location")
    return list(zip(inputs, predictions, strict=True)), errors


def request(item, runtime, prompt, context, budget=REPAIR_BUDGET):
    repair_config = replace(CONFIG, context_limit=context, max_new_tokens=budget)
    return generate_sql({**item, "prompt": prompt, "prompt_sha256": digest(prompt)},
                        {**runtime, "config": repair_config})


def repairs(item, runtime, sql, error):
    task = item["prompt"].removesuffix("SQL:").rstrip()
    feedback = f"\n\nPrevious SQL:\n{sql}\n\nSQLite execution error:\n{error}\n\n"
    one_stage = request(
        item, runtime, task + feedback + "Fix the query so it answers the original question. "
        "Use SQLite and only tables and columns in the schema. Return one SELECT or WITH query "
        "with no explanation.\n\nSQL:", 3328,
    )
    analysis_task = "Schema:\n" + task.split("Schema:\n", 1)[1]
    analysis = request(
        item, runtime, ANALYSIS_HEADER + "\n\n" + analysis_task + feedback
        + ANALYSIS_INSTRUCTION + "\n\nBrief analysis:", 4096,
    )
    remaining = REPAIR_BUDGET - analysis["generated_token_count"]
    draft = analysis["raw_model_output"].strip()
    refined = None
    if draft and remaining > 0:
        final_prompt = (
            "Use the schema and evidence as reference data. Generate a single SQLite query. Quote identifiers when needed.\n\n"
            + task + feedback + "Draft repair analysis (may contain mistakes):\n" + draft
            + "\n\nUse the schema, question, error, and draft analysis to produce the corrected query. "
            "Check the draft against the schema. Return only one complete SQLite SELECT or WITH query. "
            "Do not output analysis or explanations.\n\nSQL:"
        )
        refined = request(item, runtime, final_prompt, 4096, remaining)
    return one_stage, analysis, refined


def compare(item, greedy, error, runtime):
    db = str((ROOT / item["database_path"]).resolve())
    signatures = {}

    def candidate(row, source):
        sql = row["predicted_sql"] if row["generation_status"] == "generated" else None
        if sql not in signatures:
            signatures[sql] = score_query(db, sql, DATABASE_ROOT)
        return {"source": source, "sql": sql, "status": row["generation_status"], "execution": signatures[sql]}

    first = candidate(greedy, "grpo_greedy")
    if error and first["execution"]["state"] in {"error", "timeout"}:
        one_stage, analysis, refined = repairs(item, runtime, first["sql"], error)
    else:
        one_stage = analysis = refined = None
    samples = []
    for i in range(1, 4):
        seed = int(digest([CONFIG.seed, item["sample_id"], i])[:8], 16)
        row = generate_sql(item, runtime, sample_seed=seed)
        if row["generation_status"] in {"generation_error", "context_exceeded"}:
            raise RuntimeError(f"{item['sample_id']}: {row['error_message']}")
        samples.append(candidate(row, f"sample_{i}"))
    choices = {}
    for mode, repaired in (("a4", one_stage), ("a4_cot", refined)):
        fallback = candidate(repaired, mode + "_repair") if repaired else None
        baseline = first
        if fallback and fallback["execution"]["state"] in {"complete", "incomplete"}:
            baseline = fallback
        pool = [baseline, *samples]
        chosen = pool[select_candidate(pool)]
        prediction = prediction_record(item, CONFIG)
        prediction.update(predicted_sql=chosen["sql"], generation_status=chosen["status"])
        choices[mode] = {"chosen": chosen["source"], "fallback": fallback, "prediction": prediction}
    return {"sample_id": item["sample_id"], "initial": [first, *samples],
            "sqlite_error": error, "selected": choices,
            "repair_attempts": {"single": one_stage, "analysis": analysis, "refined": refined}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "smoke", "full"))
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="Directory containing adapter/ and grpo_reference/")
    parser.add_argument("--inputs", type=Path, required=True,
                        help="Frozen Mini-Dev prompt JSONL used for the GRPO predictions")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve(strict=True)
    pairs, errors = prepare(run_dir, args.inputs.resolve(strict=True))
    print(f"Verified adapter, 500 frozen prompts and GRPO predictions. Repairable greedy failures: {len(errors)}.", flush=True)
    if args.mode == "check":
        return
    if args.mode == "smoke":
        failed = [p for p in pairs if p[0]["sample_id"] in errors]
        other = [p for p in pairs if p[0]["sample_id"] not in errors]
        repair_cases = failed[:5]
        pairs = repair_cases + other[:20 - len(repair_cases)]
    out = run_dir / args.mode
    out.mkdir(exist_ok=True)
    with (run_dir / ".gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = out / "manifest.json"
        contract = {"code": file_digest(Path(__file__)),
                    "source": file_digest(run_dir / "grpo_reference/generation_manifest.json"),
                    "errors": file_digest(run_dir / "grpo_reference/repairable_errors.json"),
                    "ids": [item["sample_id"] for item, _ in pairs]}
        if manifest.exists() and json.loads(manifest.read_text()) != contract:
            raise RuntimeError("Saved run differs from current code or inputs")
        if not manifest.exists():
            write_json(manifest, contract)
        runtime, records = None, []
        for i, (item, greedy) in enumerate(pairs, start=1):
            saved = out / f"question-{i:03}.json"
            if saved.exists():
                rec = json.loads(saved.read_text())
                if rec["sample_id"] != item["sample_id"]:
                    raise RuntimeError("Wrong sample in cache")
            else:
                if runtime is None:
                    from peft import PeftModel
                    runtime = load_baseline_model(CONFIG, allow_gpu=True)
                    runtime["model"] = PeftModel.from_pretrained(
                        runtime["model"], str(run_dir / "adapter"), is_trainable=False).eval()
                rec = compare(item, greedy, errors.get(item["sample_id"]), runtime)
                temporary = saved.with_suffix(".tmp")
                write_json(temporary, rec)
                temporary.replace(saved)
            records.append(rec)
            print(f"[{i}/{len(pairs)}] {rec['sample_id']} " + ", ".join(
                f"{mode}={data['chosen']}" for mode, data in rec["selected"].items()), flush=True)
        for mode in ("a4", "a4_cot"):
            path = out / f"{mode}.jsonl"
            temporary = path.with_suffix(".tmp")
            with temporary.open("w") as handle:
                for rec in records:
                    handle.write(json.dumps(rec["selected"][mode]["prediction"], ensure_ascii=False) + "\n")
            temporary.replace(path)
        print(f"COMPLETE {len(records)}/{len(pairs)}; results: {out}", flush=True)


if __name__ == "__main__":
    main()
