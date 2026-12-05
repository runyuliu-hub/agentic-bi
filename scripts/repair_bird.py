"""Repair QLoRA predictions once using SQLite execution errors and the saved adapter."""

import argparse
from dataclasses import replace
import json
from hashlib import sha256
from pathlib import Path

from agentic_bi.baseline import (
    BaselineConfig,
    generate_sql,
    load_baseline_model,
    write_jsonl_record,
)
from agentic_bi.bird import load_records
from agentic_bi.evaluation import SEPARATOR

SMOKE_ERRORS = ("no such column:", "no such table:", "syntax error")
REPAIRABLE_ERRORS = (*SMOKE_ERRORS, "no such function:", "ambiguous column name:")


def repair_candidates(inputs, predictions, failures):
    inputs_by_id = {row["sample_id"]: row for row in inputs}
    predictions_by_id = {row["sample_id"]: row for row in predictions}
    if len(inputs_by_id) != 500 or len(inputs) != 500 or len(predictions) != 500:
        raise ValueError("Expected the saved full 500-example run")
    if inputs_by_id.keys() != predictions_by_id.keys():
        raise ValueError("Input and prediction IDs differ")
    candidates = {}
    for row in failures:
        error = row.get("execution_error") or ""
        if (row["phase"] != "prediction" or row["prediction_executed"]
                or row["generation_status"] != "generated"
                or not error.startswith("OperationalError:")):
            continue
        detail = error.removeprefix("OperationalError:").strip()
        kind = next((kind for kind in REPAIRABLE_ERRORS if kind in detail), None)
        if kind is None:
            continue
        sid = row["sample_id"]
        if sid in candidates or predictions_by_id[sid]["predicted_sql"] != row["predicted_sql"]:
            raise ValueError(f"Invalid failure-to-prediction mapping for {sid}")
        candidates[sid] = (kind, detail, inputs_by_id[sid], row["predicted_sql"])
    return candidates


def original_generator_config(adapter, manifest_path, inputs_path):
    manifest = json.loads(manifest_path.read_text())
    adapter_config_path = adapter / "adapter_config.json"
    adapter_config = json.loads(adapter_config_path.read_text())
    expected_files = {
        inputs_path: "inputs_sha256",
        adapter_config_path: "adapter_config_sha256",
        adapter / "adapter_model.safetensors": "adapter_sha256",
    }
    for path, key in expected_files.items():
        if sha256(path.read_bytes()).hexdigest() != manifest[key]:
            raise ValueError(f"File does not match generation manifest: {path}")
    if adapter_config["revision"] != manifest["base_revision"] or manifest["do_sample"] is not False:
        raise ValueError("Repair requires the same pinned base and greedy generation policy")
    return BaselineConfig(
        model_id=adapter_config["base_model_name_or_path"], revision=manifest["base_revision"],
        context_limit=manifest["context_limit"], max_new_tokens=manifest["max_new_tokens"],
        seed=manifest["seed"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--inputs", type=Path, help="Override the legacy sibling inputs filename")
    parser.add_argument("--generation-manifest", type=Path, help="Freeze the original generator and adapter settings")
    parser.add_argument("--repair-context-limit", type=int, help="Context budget including error feedback")
    parser.add_argument("--evaluation", required=True, type=Path)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="A new output directory")
    parser.add_argument("--full", action="store_true", help="Repair all eligible errors")
    parser.add_argument("--plan", action="store_true", help="List counts without loading the model")
    args = parser.parse_args()
    if not args.plan and args.output is None:
        parser.error("--output is required unless using --plan")

    prediction_path = args.predictions.resolve()
    stem = prediction_path.name.removesuffix("_predictions.jsonl")
    inputs_path = args.inputs.resolve() if args.inputs else prediction_path.with_name(stem + "_inputs.jsonl")
    integrity = json.loads((args.evaluation / "integrity.json").read_text())
    if not integrity["unchanged"]:
        raise ValueError("Source evaluation integrity check failed")
    for path in (prediction_path, inputs_path):
        if integrity["sha256_after"].get(str(path)) != sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"File does not match the source evaluation: {path}")

    config = original_generator_config(args.adapter, args.generation_manifest, inputs_path) if args.generation_manifest else None
    if args.repair_context_limit is not None:
        if config is None or args.repair_context_limit < config.context_limit:
            parser.error("--repair-context-limit requires a manifest and cannot shrink its context budget")
        config = replace(config, context_limit=args.repair_context_limit)
    predictions = load_records(prediction_path)
    candidates = repair_candidates(
        load_records(inputs_path), predictions, load_records(args.evaluation / "failures.jsonl"),
    )
    if args.full:
        selected = candidates
    else:
        selected = {}
        for kind in SMOKE_ERRORS:
            sid = next(sid for sid, candidate in candidates.items() if candidate[0] == kind)
            selected[sid] = candidates[sid]
    print(f"Repair attempts: {len(selected)} of {len(candidates)} eligible examples.")
    if args.plan:
        for sid, (kind, _, _, _) in selected.items():
            print(sid, kind)
        return

    from peft import PeftModel
    from transformers import AutoTokenizer

    if config is None:
        saved = json.loads((args.adapter / "inference_manifest.json").read_text())
        config = BaselineConfig(model_id=saved["model_id"], revision=saved["resolved_model_revision"])
    args.output.mkdir(parents=True, exist_ok=False)
    print("Loading Llama and QLoRA adapter...", flush=True)
    runtime = load_baseline_model(config, allow_gpu=True)
    tokenizer = AutoTokenizer.from_pretrained(
        str(args.adapter.resolve()), local_files_only=True, trust_remote_code=False,
    )
    runtime["tokenizer"] = tokenizer
    runtime["model"] = PeftModel.from_pretrained(
        runtime["model"], str(args.adapter.resolve()), is_trainable=False,
    ).eval()
    runtime["model"].config.use_cache = True
    runtime["eos_token_ids"] = list(dict.fromkeys(
        token for token in (tokenizer.eos_token_id, tokenizer.get_vocab().get("<|eot_id|>"))
        if token is not None
    ))

    repaired = {}
    with (args.output / "attempts.jsonl").open("x", buffering=1, encoding="utf-8") as handle:
        for index, (sid, (_, error, item, original_sql)) in enumerate(selected.items(), 1):
            repair_prompt = (
                f"{item['prompt'].removesuffix('SQL:').rstrip()}\n\n"
                f"Previous SQL:\n{original_sql}\n\nSQLite execution error:\n{error}\n\n"
                "Fix the query so it answers the original question. Use SQLite and only tables "
                "and columns in the schema. Return one SELECT or WITH query with no explanation."
                "\n\nSQL:"
            )
            prompt_hash = sha256(repair_prompt.encode("utf-8")).hexdigest()
            attempt = generate_sql({**item, "prompt": repair_prompt, "prompt_sha256": prompt_hash},
                                   runtime)
            accepted = (
                attempt["generation_status"] == "generated"
                and SEPARATOR not in attempt["predicted_sql"]
            )
            if accepted:
                repaired[sid] = attempt
            write_jsonl_record(handle, {
                "sample_id": sid, "original_sql": original_sql, "sqlite_error": error,
                "replacement_written": accepted, "attempt": attempt,
            })
            print(f"[{index}/{len(selected)}] {sid}: {attempt['generation_status']}", flush=True)

    output = args.output / "repaired_predictions.jsonl"
    with output.open("x", encoding="utf-8") as handle:
        for row in predictions:
            write_jsonl_record(handle, repaired.get(row["sample_id"], row))
    print(f"Completed: {len(selected)} attempted, {len(repaired)} replacements. Predictions: {output}")


if __name__ == "__main__":
    main()
