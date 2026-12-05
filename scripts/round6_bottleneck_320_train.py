#!/usr/bin/env python3
"""Run controlled Bottleneck Adapter Tuning and select an adapter by held-out validation EX."""
import argparse
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

from round2_preflight import CAPS, MODEL, RAW, REVISION, ROOT, read_inputs
from round6_bottleneck_320_model import CONFIG, load_model, restore, save_adapter, smoke

from agentic_bi.baseline import extract_sql
from agentic_bi.finetune import ResponseOnlyCollator, file_digest, write_json


def validation_probe(rows, count=100):
    databases = {}
    for row, feature in rows:
        databases.setdefault(row["db_id"], []).append((row, feature))
    probe = []
    for index in range(max(map(len, databases.values()))):
        for items in databases.values():
            if index < len(items):
                probe.append(items[index])
                if len(probe) == count:
                    return probe
    return probe


def main():
    import torch
    from transformers import AutoTokenizer, Trainer, TrainerCallback, TrainingArguments

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-length", type=int, choices=CAPS, default=3072)
    parser.add_argument("--epochs", type=int, default=2, choices=(2,))
    parser.add_argument("--hours", type=float, required=True, help="Maximum elapsed job hours")
    parser.add_argument("--resume", action="store_true", help="Resume the latest trainer checkpoint in --output")
    parser.add_argument("--complete-epochs", action="store_true",
                        help="Keep training through validation plateaus for the requested epochs")
    args = parser.parse_args()
    if not math.isfinite(args.hours) or args.hours <= 0:
        parser.error("--hours must be finite and positive")
    deadline = time.monotonic() + args.hours * 3600
    out = args.output.resolve()
    if not args.resume:
        (out / "checkpoints").mkdir(parents=True)
    from transformers.trainer_utils import get_last_checkpoint

    resume_checkpoint = get_last_checkpoint(str(out / "checkpoints")) if args.resume else None
    if args.resume and not resume_checkpoint:
        raise RuntimeError("No checkpoint found under --output")
    if shutil.disk_usage(out).free < 5 * 2**30:
        raise RuntimeError("Need 5 GiB free for optimizer checkpoints and selected adapters")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dataset, audit, coverage, duplicates = read_inputs(tokenizer, args.max_length)
    probe = validation_probe(dataset["validation"])
    if not probe or not dataset["train"]:
        raise RuntimeError("Training and validation must each contain eligible rows")
    contract = {
        "base_revision": REVISION, "model_id": MODEL, "coverage": {str(limit): dict(counts) for limit, counts in coverage.items()}, "duplicates": duplicates,
        "validation_probe_ids": [row["sample_id"] for row, _ in probe],
        "metadata_sha256": file_digest(RAW / "train_metadata/data/train-00000-of-00001.jsonl"),
        "adapter_sha256": file_digest(Path(__file__).with_name("round6_bottleneck_320_model.py")),
        "trainer_sha256": file_digest(Path(__file__)),
        "schema_sha256": file_digest(ROOT / "src/agentic_bi/schema_context.py"),
        "arguments": {"output": str(out), "epochs": args.epochs, "max_length": args.max_length,
                      "complete_epochs": args.complete_epochs},
    }
    if args.resume:
        if json.loads((out / "training_manifest.json").read_text()) != contract:
            raise RuntimeError("Resume configuration or data differs from the original run")
    else:
        write_json(out / "data_audit.json", audit)
        write_json(out / "training_manifest.json", contract)
    ref = ROOT / "results/round2/llama_3072_epoch2"
    historical = json.loads((ref / "training_manifest.json").read_text())
    for key in ("base_revision","metadata_sha256","schema_sha256","validation_probe_ids","coverage","duplicates"):
        assert contract[key] == historical[key], key
    assert audit == json.loads((ref / "data_audit.json").read_text())
    assert [len(dataset[k]) for k in ("train","validation")] == [5985,616]
    write_json(out / "split_manifest.json", {k:[r["sample_id"] for r,_ in rows] for k,rows in dataset.items()})
    write_json(out / "tokenization_audit.json", {"audit":"data_audit.json","same_as_round2":True,
        "max_text_tokens":3072,"extra_kv_positions":0,"extra_truncation":False})
    if not args.resume:
        smoke(dataset["train"],tokenizer,out)
    model = load_model()
    write_json(out / "bottleneck_config.json", CONFIG)
    torch.cuda.reset_peak_memory_stats()
    steps_per_epoch = math.ceil(len(dataset["train"]) / 16)
    save_steps = max(1, math.ceil(steps_per_epoch / 4))

    options = args

    class ValidateAndSelect(TrainerCallback):
        best = -1
        best_path = None
        checks_without_improvement = 0

        def on_step_end(self, args, state, control, **kwargs):
            if time.monotonic() >= deadline:
                control.should_training_stop = True
                control.should_save = True
            return control

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs and not math.isfinite(logs["loss"]):
                raise RuntimeError("Non-finite training loss")

        def on_save(self, args, state, control, **kwargs):
            if time.monotonic() >= deadline:
                return control
            path = out / f"validation-{state.global_step}.jsonl"
            model.eval()
            with path.open("x", encoding="utf-8") as sink, torch.inference_mode():
                for row, feature in probe:
                    if time.monotonic() >= deadline:
                        control.should_training_stop = True
                        return control
                    prefix_length = next(i for i, label in enumerate(feature["labels"]) if label != -100)
                    prefix = torch.tensor([feature["input_ids"][:prefix_length]], device="cuda")
                    output = model.generate(
                        input_ids=prefix, attention_mask=torch.ones_like(prefix), do_sample=False,
                        max_new_tokens=512, use_cache=True, pad_token_id=tokenizer.pad_token_id,
                    )
                    text = tokenizer.decode(output[0, prefix_length:], skip_special_tokens=True)
                    try:
                        prediction = extract_sql(text)
                    except ValueError:
                        prediction = None
                    sink.write(json.dumps({
                        "sample_id": row["sample_id"], "database_path": row["database_path"],
                        "target_sql": row["target_sql"], "prediction": prediction, "raw_model_output": text,
                    }) + "\n")
                    sink.flush()
            model.train()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                control.should_training_stop = True
                return control
            try:
                result = subprocess.check_output(
                    [str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/round2_validate.py"), str(path)],
                    cwd=ROOT, text=True, timeout=remaining,
                    env=os.environ | {"PYTHONPATH": str(ROOT / "src")},
                )
            except subprocess.TimeoutExpired:
                control.should_training_stop = True
                return control
            score = json.loads(result)
            write_json(out / f"validation-{state.global_step}.json", score)
            print(f"step={state.global_step} validation_EX={score['correct']}/{score['count']}", flush=True)
            if score["correct"] > self.best:
                candidate = out / f"best-step-{state.global_step}"
                save_adapter(model, candidate)
                tokenizer.save_pretrained(candidate)
                write_json(out / "best_adapter.json", {
                    "path": str(candidate), "model_id": MODEL,
                    "resolved_model_revision": REVISION, "step": state.global_step,
                    "validation_correct": score["correct"], "validation_count": score["count"],
                })
                self.best = score["correct"]
                self.best_path = candidate
                self.checks_without_improvement = 0
            else:
                self.checks_without_improvement += 1
                if self.checks_without_improvement >= 2 and not options.complete_epochs:
                    control.should_training_stop = True
                    print("Stopping after two validation checks without improvement.", flush=True)
            return control

    selector = ValidateAndSelect()
    best_manifest = out / "best_adapter.json"
    if args.resume and best_manifest.is_file():
        best = json.loads(best_manifest.read_text())
        selector.best = best["validation_correct"]
        selector.best_path = Path(best["path"])
    class AdapterTrainer(Trainer):
        def _save(self, output_dir=None, state_dict=None):
            save_adapter(self.model, output_dir or self.args.output_dir)

        def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
            restore(self.model if model is None else model, resume_from_checkpoint)

    # The pinned Trainer checks this integration flag for a frozen 4-bit base
    # with externally attached trainable adapters during construction.
    model._hf_peft_config_loaded = True
    trainer = AdapterTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(out / "checkpoints"), num_train_epochs=args.epochs, per_device_train_batch_size=1,
            gradient_accumulation_steps=16, bf16=True, learning_rate=1e-4,
            weight_decay=0.01, max_grad_norm=1.0, optim="paged_adamw_8bit",
            lr_scheduler_type="cosine", warmup_ratio=0.03, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
             group_by_length=True,
            save_strategy="steps", save_steps=save_steps, save_total_limit=2,
            logging_steps=10, logging_first_step=True, logging_nan_inf_filter=False, disable_tqdm=True,
            report_to=[], seed=42, data_seed=42,
        ),
        train_dataset=[feature for _, feature in dataset["train"]],
        data_collator=ResponseOnlyCollator(tokenizer.pad_token_id),
        processing_class=tokenizer, callbacks=[selector],
    )
    model._hf_peft_config_loaded = False
    write_json(out / "training_arguments.json", trainer.args.to_dict())
    write_json(out / "run_contract.json", contract | {"method":"bottleneck_adapter", "architecture":CONFIG, "gradient_checkpointing":True,
        "selection":"earliest best held-out EX","max_steps":trainer.args.max_steps})
    write_json(out / "provenance.json", {"packages":subprocess.check_output([".venv-gpu/bin/python","-m","pip","freeze"],text=True).splitlines(),
        "entrypoint_sha256":file_digest(Path(__file__)), "model_code_sha256":file_digest(Path(__file__).with_name("round6_bottleneck_320_model.py"))})
    result = trainer.train(resume_from_checkpoint=resume_checkpoint)
    trainer.save_state()
    trainer.save_metrics("train", result.metrics)
    trainer.state.save_to_json(str(out / "trainer_state.json"))
    write_json(out / "train_results.json", result.metrics)
    assert trainer.state.epoch == 2 and trainer.state.global_step == 750
    write_json(out / "resource_usage.json", {"peak_allocated_bytes":torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes":torch.cuda.max_memory_reserved()})
    trainer.args.per_device_eval_batch_size = 1
    trainer.args.prediction_loss_only = True
    val = trainer.evaluate(eval_dataset=[f for _,f in dataset["validation"]])
    write_json(out / "validation_loss.json", val)
    import csv
    import matplotlib.pyplot as plt
    logs = [entry for entry in trainer.state.log_history if "loss" in entry]
    with (out / "loss_history.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(logs[0]),extrasaction="ignore")
        writer.writeheader()
        writer.writerows(logs)
    plt.plot([e["step"] for e in logs],[e["loss"] for e in logs])
    plt.xlabel("Optimizer step")
    plt.ylabel("Training loss")
    plt.savefig(out / "loss_curve.png")
    shutil.copytree(selector.best_path,out / "final_adapter")
    if selector.best_path is None:
        raise RuntimeError("No validation-scored adapter was selected before the time limit")


if __name__ == "__main__":
    main()
