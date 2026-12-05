#!/usr/bin/env python3
"""Prepare auditable Round 2 inputs and run a bounded L4 QLoRA smoke test."""
import argparse
import shutil
import time
from collections import Counter
from pathlib import Path

from agentic_bi.bird import load_records
from agentic_bi.finetune import (
    ResponseOnlyCollator, file_digest, prepare_training_records,
    split_by_database, tokenize_records, write_json,
)
from agentic_bi.schema_context import context_prompts, sqlite_contexts

MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
REVISION = "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2"
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/bird/raw"
METADATA = RAW / "train_metadata/data/train-00000-of-00001.jsonl"
DATABASES = RAW / "round2_training/train/train_databases"
MINI_DEV = RAW / "mini_dev_questions.json"
CAPS = (2048, 3072, 4096)
RESPONSE_RESERVE = 512


def read_inputs(tokenizer, cap):
    reference = load_records(MINI_DEV)
    records, duplicates = prepare_training_records(
        load_records(METADATA), DATABASES, heldout_db_ids={row["db_id"] for row in reference})
    train, validation = split_by_database(records, validation_fraction=0.1, seed=42)
    schema = {row["db_id"]: sqlite_contexts(row["database_path"])
              for row in {row["db_id"]: row for row in records}.values()}
    coverage = {length: Counter() for length in CAPS}
    eligible = {"train": [], "validation": []}
    audit = []
    for label, rows in (("train", train), ("validation", validation)):
        for row in rows:
            prompts = context_prompts(row, schema[row["db_id"]], tokenizer, min(CAPS) - RESPONSE_RESERVE)
            encodings = {}
            record = {"sample_id": row["sample_id"], "db_id": row["db_id"], "split": label}
            for length in CAPS:
                chosen = next((prompt for prompt, tokens in prompts if tokens <= length - RESPONSE_RESERVE), None)
                if chosen is not None and chosen not in encodings:
                    features, stats = tokenize_records([dict(row, prompt=chosen)], tokenizer, max_seq_length=100_000)
                    encodings[chosen] = (features[0], stats[0]["total_tokens"])
                feature, count = encodings.get(chosen, (None, None))
                keep = count is not None and count <= length
                coverage[length][label] += keep
                record[str(length)] = count if keep else None
                if length == cap and keep:
                    eligible[label].append((dict(row, prompt=chosen), feature))
            audit.append(record)
    return eligible, audit, coverage, len(duplicates)


def load_qlora():
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig, set_seed

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected a single BF16-capable GPU")
    set_seed(42)
    torch.cuda.reset_peak_memory_stats()
    base = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16),
        device_map={"": 0}, attn_implementation="sdpa",
    )
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(
        base, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(base, LoraConfig(
        task_type="CAUSAL_LM", r=32, lora_alpha=64, lora_dropout=0.05, revision=REVISION,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    trainable = [name for name, weight in model.named_parameters() if weight.requires_grad]
    assert trainable and all("lora_" in name for name in trainable)
    return model


def smoke(features, tokenizer, out, cap, steps):
    import torch
    from transformers import Trainer, TrainingArguments

    if shutil.disk_usage(out).free < 3 * 2**30:
        raise RuntimeError("Need at least 3 GiB free for this checkpoint smoke test")
    model = load_qlora()
    longest = sorted(features, key=lambda row: len(row["input_ids"]), reverse=True)
    sample = longest[:16]
    if steps > 1:
        stride = len(features) / (16 * (steps - 1))
        sample += [features[int(i * stride)] for i in range(16 * (steps - 1))]
    assert len(sample) == steps * 16
    args = TrainingArguments(
        output_dir=str(out), max_steps=steps, per_device_train_batch_size=1,
        gradient_accumulation_steps=16, bf16=True, learning_rate=1e-4,
        weight_decay=0.01, max_grad_norm=1.0, optim="paged_adamw_8bit",
        lr_scheduler_type="cosine", warmup_ratio=0.03,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        save_strategy="steps", save_steps=steps, save_total_limit=1, logging_steps=1,
        logging_first_step=True, report_to=[], disable_tqdm=True, seed=42,
    )
    trainer = Trainer(model=model, args=args, train_dataset=sample,
                      data_collator=ResponseOnlyCollator(tokenizer.pad_token_id), processing_class=tokenizer)
    started = time.monotonic()
    result = trainer.train()
    elapsed = time.monotonic() - started
    checkpoint = out / f"checkpoint-{steps}"
    assert trainer.state.global_step == steps
    assert (checkpoint / "optimizer.pt").is_file() and (checkpoint / "scheduler.pt").is_file()
    assert any(
        torch.count_nonzero(weight).item() for name, weight in model.named_parameters()
        if "lora_B" in name and weight.requires_grad
    ), "Expected optimizer to update LoRA B"
    model.load_adapter(str(checkpoint), adapter_name="smoke_reload")
    tokenizer.save_pretrained(out / "tokenizer")
    write_json(out / "smoke_summary.json", {
        "steps": steps, "max_seq_length": cap, "longest_sample_tokens": len(sample[0]["input_ids"]),
        "train_loss": result.training_loss, "elapsed_seconds": elapsed,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "checkpoint_bytes": sum(p.stat().st_size for p in checkpoint.rglob("*") if p.is_file()),
        "checkpoint_adapter_reloaded": True,
    })
    print((out / "smoke_summary.json").read_text(), flush=True)


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-length", type=int, choices=CAPS, default=3072)
    parser.add_argument("--smoke-steps", type=int, choices=(0, 2), default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    features, audit, coverage, duplicates = read_inputs(tokenizer, args.max_length)
    write_json(args.output / "train_input_audit.json", audit)
    write_json(args.output / "coverage.json", {
        "retained": coverage, "exact_duplicates": duplicates, "base_revision": REVISION,
        "metadata_sha256": file_digest(METADATA), "response_reserve": RESPONSE_RESERVE,
        "schema_source_sha256": file_digest(ROOT / "src/agentic_bi/schema_context.py"),
        "entrypoint_sha256": file_digest(Path(__file__)),
    })
    print((args.output / "coverage.json").read_text(), flush=True)
    if args.smoke_steps:
        smoke([feature for _, feature in features["train"]], tokenizer, args.output, args.max_length, args.smoke_steps)


if __name__ == "__main__":
    main()
