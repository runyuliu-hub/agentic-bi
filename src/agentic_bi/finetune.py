"""CPU-safe data and checkpoint helpers for notebooks/finetune.ipynb.

Importing this module does not download data, import torch, or load model weights.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from agentic_bi.bird import find_databases, schema_for_database, schema_to_text


@dataclass(frozen=True)
class FinetuneConfig:
    model_id: str = "meta-llama/Meta-Llama-3-8B-Instruct"
    model_revision: str = "main"  # Resolved to a commit before downloading weights.
    run_name: str = "llama3_8b_qlora_2ep_v1"
    seed: int = 11785
    num_train_epochs: int = 2
    validation_fraction: float = 0.1  # Fraction of training database IDs, not rows.
    max_seq_length: int = 4096
    learning_rate: float = 2e-4
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    max_grad_norm: float = 0.3
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: str = "all-linear"
    logging_steps: int = 10
    save_total_limit: int = 2

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.run_name):
            raise ValueError("run_name must be a single safe directory name")
        for name in ("num_train_epochs", "max_seq_length", "per_device_train_batch_size",
                     "per_device_eval_batch_size", "gradient_accumulation_steps", "lora_r",
                     "lora_alpha", "logging_steps", "save_total_limit"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not 0 < self.validation_fraction < 1:
            raise ValueError("validation_fraction must be between zero and one")
        if not 0 <= self.lora_dropout < 1 or not 0 <= self.warmup_ratio < 1:
            raise ValueError("Invalid dropout or warmup ratio")
        if self.learning_rate <= 0 or self.max_grad_norm <= 0 or self.weight_decay < 0:
            raise ValueError("Invalid optimizer configuration")
        if self.save_total_limit < 2:
            raise ValueError("Keep at least the best and most recent checkpoint")


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def write_json(path, value):
    """Replace a small run artifact atomically within its already-reserved directory."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def build_prompt(sample):
    """Match the original project notebook's Section 7 prompt; never include target SQL."""
    return (
        "You are given a database schema and a natural-language question. "
        "Return one valid SQLite query.\n\n"
        f"Schema:\n{sample['schema_text']}\n\n"
        f"Evidence:\n{sample.get('evidence', '')}\n\n"
        f"Question:\n{sample['question']}\n\nSQL:"
    )


def prepare_training_records(metadata, database_root, heldout_db_ids=()):
    """Join metadata directly to training SQLite schemas and audit exact duplicates."""
    if not metadata:
        raise ValueError("Training metadata is empty")
    required = ("db_id", "question")
    for index, row in enumerate(metadata):
        if any(not isinstance(row.get(k), str) or not row[k].strip() for k in required):
            raise ValueError(f"Invalid training identity/question at row {index}")
        target = row.get("target_sql", row.get("SQL"))
        if not isinstance(target, str) or not target.strip():
            raise ValueError(f"Missing target SQL at row {index}")
        if "target_sql" in row and "SQL" in row and row["target_sql"] != row["SQL"]:
            raise ValueError(f"Conflicting SQL targets at row {index}")
        if not isinstance(row.get("evidence", ""), str):
            raise TypeError(f"Invalid evidence at row {index}")
    db_ids = {row["db_id"] for row in metadata}
    overlap = db_ids & set(heldout_db_ids)
    if overlap:
        raise ValueError(f"Training databases overlap Mini-Dev: {sorted(overlap)}")
    databases = find_databases(Path(database_root))
    missing = db_ids - databases.keys()
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} training databases, e.g. {sorted(missing)[:5]}. "
            "Run scripts/download_bird.py --train-databases first."
        )
    schema_text = {db_id: schema_to_text(schema_for_database(databases[db_id]))
                   for db_id in sorted(db_ids)}
    if not all(schema_text.values()):
        raise ValueError("At least one training database has an empty schema")
    prepared, duplicates, seen, sample_ids = [], [], {}, set()
    for index, row in enumerate(metadata):
        sample_id = row.get("sample_id", f"train_{index}")
        if not isinstance(sample_id, str) or not sample_id or sample_id in sample_ids:
            raise ValueError(f"Invalid or duplicate training sample_id: {sample_id}")
        sample_ids.add(sample_id)
        target = row.get("target_sql", row.get("SQL"))
        # Retain distinct evidence and SQL literals; no SQL case/whitespace normalization.
        duplicate_key = (row["db_id"], row["question"], row.get("evidence", ""), target)
        if duplicate_key in seen:
            duplicates.append({"sample_id": sample_id, "kept_sample_id": seen[duplicate_key]})
            continue
        seen[duplicate_key] = sample_id
        item = {"sample_id": sample_id, "db_id": row["db_id"], "question": row["question"],
                "evidence": row.get("evidence", ""), "target_sql": target,
                "database_path": str(databases[row["db_id"]]),
                "schema_text": schema_text[row["db_id"]]}
        item["prompt"] = build_prompt(item)
        prepared.append(item)
    return prepared, duplicates


def split_by_database(records, validation_fraction=0.1, seed=11785):
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    if len({r["sample_id"] for r in records}) != len(records):
        raise ValueError("Duplicate sample IDs before split")
    database_ids = sorted({row["db_id"] for row in records},
                          key=lambda db: (json_digest([seed, db]), db))
    if len(database_ids) < 2:
        raise ValueError("Need at least two databases for a disjoint validation split")
    count = min(len(database_ids) - 1, max(1, math.ceil(len(database_ids) * validation_fraction)))
    validation_ids = set(database_ids[:count])
    train = sorted((r for r in records if r["db_id"] not in validation_ids),
                   key=lambda r: r["sample_id"])
    validation = sorted((r for r in records if r["db_id"] in validation_ids),
                        key=lambda r: r["sample_id"])
    return train, validation


def tokenize_records(records, tokenizer, max_seq_length):
    """Use the chat template and train only on SQL response + its end-of-turn token."""
    features, audit = [], []
    for row in records:
        messages = [{"role": "user", "content": row["prompt"]}]
        prefix = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, truncation=False,
        )
        full = tokenizer.apply_chat_template(
            messages + [{"role": "assistant", "content": row["target_sql"]}],
            tokenize=True, add_generation_prompt=False, truncation=False,
        )
        if full[:len(prefix)] != prefix or len(full) <= len(prefix):
            raise ValueError(f"Cannot isolate assistant response for {row['sample_id']}")
        kept = len(full) <= max_seq_length
        audit.append({"sample_id": row["sample_id"], "db_id": row["db_id"],
                      "prompt_tokens": len(prefix), "total_tokens": len(full),
                      "response_tokens": len(full) - len(prefix), "kept": kept,
                      "reason": "included" if kept else "exceeds_max_seq_length"})
        if kept:
            features.append({"input_ids": full, "attention_mask": [1] * len(full),
                             "labels": [-100] * len(prefix) + full[len(prefix):]})
    if not features:
        raise ValueError("No examples fit max_seq_length; inspect token lengths or increase the limit")
    return features, audit


def pad_features(features, pad_token_id):
    """Right-pad labels by position, preserving real EOS labels even when PAD == EOS."""
    if not features:
        raise ValueError("Cannot collate an empty batch")
    width = max(len(row["input_ids"]) for row in features)
    batch = {key: [] for key in ("input_ids", "attention_mask", "labels")}
    for row in features:
        length = len(row["input_ids"])
        if length != len(row["attention_mask"]) or length != len(row["labels"]):
            raise ValueError("Token, attention and label lengths differ")
        extra = width - length
        batch["input_ids"].append(row["input_ids"] + [pad_token_id] * extra)
        batch["attention_mask"].append(row["attention_mask"] + [0] * extra)
        batch["labels"].append(row["labels"] + [-100] * extra)
    return batch


@dataclass
class ResponseOnlyCollator:
    pad_token_id: int

    def __call__(self, features):
        import torch

        return {name: torch.tensor(values, dtype=torch.long)
                for name, values in pad_features(features, self.pad_token_id).items()}


def validate_checkpoint(checkpoint, run_dir):
    """Require full Trainer state; a final inference adapter is not resumable state."""
    checkpoint, run_dir = Path(checkpoint).resolve(), Path(run_dir).resolve()
    if checkpoint.parent != run_dir or not re.fullmatch(r"checkpoint-\d+", checkpoint.name):
        raise ValueError("Resume checkpoint must be checkpoint-N directly under this run directory")
    required = ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json",
                "optimizer.pt", "scheduler.pt", "rng_state.pth")
    missing = [name for name in required if not (checkpoint / name).is_file()]
    if missing:
        raise ValueError(f"Incomplete training checkpoint: {missing}")
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    step = int(checkpoint.name.removeprefix("checkpoint-"))
    if state.get("global_step") != step:
        raise ValueError("Checkpoint step and trainer state disagree")
    return str(checkpoint)


def prepare_run(run_dir, contract, resume_checkpoint=None):
    """Never silently overwrite a run or resume with changed inputs/configuration."""
    run_dir = Path(run_dir)
    if resume_checkpoint is not None:
        checkpoint = validate_checkpoint(resume_checkpoint, run_dir)
        old = json.loads((run_dir / "run_contract.json").read_text())
        if old != contract:
            raise ValueError("Resume configuration/data/tokenizer/environment changed; use a new run")
        if (run_dir / "final_adapter").exists():
            raise FileExistsError("This run already exported final_adapter; use a new run name")
        return checkpoint
    run_dir.mkdir(parents=True, exist_ok=False)
    write_json(run_dir / "run_contract.json", contract)
    return None


def training_contract(config, records, split_audit, resolved_revision, tokenizer, environment):
    # Portable identity: SQLite locations can move, while schema/prompt/targets must match.
    content = [{k: v for k, v in row.items() if k != "database_path"} for row in records]
    return {"config": asdict(config), "resolved_model_revision": resolved_revision,
            "records_sha256": json_digest(content), "split_and_tokens_sha256": json_digest(split_audit),
            "chat_template_sha256": json_digest(tokenizer.chat_template),
            "environment": environment}
