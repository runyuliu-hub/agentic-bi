#!/usr/bin/env python3
"""Prepare frozen Mini-Dev inputs and generate one SQL candidate per question."""
import argparse
import json
from pathlib import Path

from round2_preflight import MODEL, RESPONSE_RESERVE, REVISION, ROOT

from agentic_bi.baseline import BaselineConfig, digest, generate_sql, load_baseline_model, write_jsonl_record
from agentic_bi.bird import load_records
from agentic_bi.finetune import file_digest, write_json
from agentic_bi.schema_context import context_prompts, sqlite_contexts

CAP = 3072
REFERENCE = ROOT / "data/bird/prepared/mini_dev.jsonl"
FIELDS = ("sample_id", "question_id", "db_id", "question", "evidence", "database_path")


def prepare(out):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    rows = load_records(REFERENCE)
    if len(rows) != 500 or len({r["sample_id"] for r in rows}) != 500:
        raise ValueError("Expected 500 unique Mini-Dev questions")
    catalog = {}
    inputs = []
    for index, row in enumerate(rows):
        sample = {key: row[key] for key in FIELDS}
        path = (ROOT / sample["database_path"]).resolve(strict=True)
        if not path.is_relative_to(ROOT / "data/bird/raw/mini_dev_complete"):
            raise ValueError(f"Unexpected Mini-Dev database path: {path}")
        if path not in catalog:
            catalog[path] = sqlite_contexts(path)
        budget = CAP - RESPONSE_RESERVE
        variants = context_prompts(sample, catalog[path], tokenizer, budget)
        prompt = next((candidate for candidate, tokens in variants if tokens <= budget), None)
        if prompt is None:
            raise ValueError(f"Context cannot fit within the frozen budget: {sample['sample_id']}")
        gold = " ".join(row["SQL"].split()).strip().rstrip(";").casefold()
        if gold and gold in " ".join(prompt.split()).casefold():
            raise ValueError(f"Verbatim reference SQL in prompt: {sample['sample_id']}")
        inputs.append(dict(sample, sample_index=index, mini_dev_index=index, prompt=prompt,
                           prompt_sha256=digest(prompt)))
    out.mkdir(parents=True)
    with (out / "inputs.jsonl").open("x", encoding="utf-8") as stream:
        for sample in inputs:
            write_jsonl_record(stream, sample)
    print(f"Prepared {len(inputs)} frozen inputs in {out}", flush=True)


def generate(out, adapter):
    from round5_last_layer_model import CONFIG, attach, restore

    inputs_path = out / "inputs.jsonl"
    inputs = load_records(inputs_path)
    if len(inputs) != 500 or len({row["sample_id"] for row in inputs}) != 500:
        raise ValueError("Frozen input coverage must be exactly 500")
    if any(set(row) != set(FIELDS) | {"sample_index", "mini_dev_index", "prompt", "prompt_sha256"}
           for row in inputs):
        raise ValueError("Unexpected input fields")
    config_file = out / "generation_manifest.json"
    predictions = out / "predictions.jsonl"
    adapter_config = json.loads((adapter / "adapter_config.json").read_text())
    if adapter_config != CONFIG:
        raise ValueError("Adapter does not match the pinned base model")
    manifest = {
        "inputs_sha256": file_digest(inputs_path),
        "adapter_path": str(adapter.resolve()),
        "adapter_sha256": file_digest(adapter / "adapter_model.safetensors"),
        "adapter_config_sha256": file_digest(adapter / "adapter_config.json"),
        "base_revision": REVISION, "context_limit": CAP,
        "max_new_tokens": RESPONSE_RESERVE, "do_sample": False, "seed": 42,
        "entrypoint_sha256": file_digest(Path(__file__)),
    }
    if config_file.is_file():
        if json.loads(config_file.read_text()) != manifest:
            raise ValueError("Cannot resume with different inputs, adapter or generation config")
    else:
        if predictions.exists():
            raise ValueError("Existing predictions lack a generation manifest")
        write_json(config_file, manifest)
    old = load_records(predictions) if predictions.is_file() else []
    if len(old) > len(inputs) or any(
        row["sample_id"] != sample["sample_id"] or row["prompt_sha256"] != sample["prompt_sha256"]
        for row, sample in zip(old, inputs)
    ):
        raise ValueError("Existing prediction rows are not a valid prefix of the frozen inputs")
    if len(old) < len(inputs):
        print(f"Loading pinned base and adapter; {len(old)}/500 predictions already saved", flush=True)
        runtime = load_baseline_model(BaselineConfig(
            model_id=MODEL, revision=REVISION, context_limit=CAP,
            max_new_tokens=RESPONSE_RESERVE, seed=42), allow_gpu=True)
        from peft import prepare_model_for_kbit_training
        # Reproduce the floating-point dtypes of the base used for checkpoint validation.
        base = prepare_model_for_kbit_training(runtime["model"], use_gradient_checkpointing=False)
        model = restore(attach(base), adapter)
        model.eval()
        runtime["model"] = model
        with predictions.open("a", encoding="utf-8") as stream:
            for index, sample in enumerate(inputs[len(old):], start=len(old)+1):
                row = generate_sql(sample, runtime)
                if row["generation_status"] in {"context_exceeded", "generation_error"}:
                    raise RuntimeError(f"{sample['sample_id']}: {row['error_message']}")
                write_jsonl_record(stream, row)
                print(f"[{index}/500] {sample['sample_id']} {row['generation_status']}", flush=True)
    write_json(out / "generation_complete.json", {"count": 500, "predictions_sha256": file_digest(predictions)})
    print("Generation complete: 500/500", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "generate"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.output)
    elif args.adapter is None:
        parser.error("generate requires --adapter")
    else:
        generate(args.output, args.adapter)


if __name__ == "__main__":
    main()
