#!/usr/bin/env python3
"""Run one pass of online, execution-reward GRPO from the Round 2 adapter."""
import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

from round2_preflight import DATABASES, MODEL, REVISION, ROOT, read_inputs

from agentic_bi.baseline import extract_sql
from agentic_bi.evaluation import evaluate_pair, load_official
from agentic_bi.finetune import file_digest, write_json

ROUND2 = ROOT / "results/round2"
SOURCE = ROUND2 / "llama_3072_epoch2/best-step-564"
GROUP_SIZE = 4
TEMPERATURE = 0.7
LEARNING_RATE = 5e-6


def reward_worker():
    official, utils, _ = load_official(ROOT)
    for line in sys.stdin:
        db, gold, candidates = json.loads(line)
        db = Path(db).resolve(strict=True)
        if not db.is_relative_to(DATABASES.resolve(strict=True)):
            raise ValueError(f"Database outside the training archive: {db}")

        def evaluate(sql):
            result = evaluate_pair(official, utils, sql, gold, db, 0)
            if result.get("execution_error", "").startswith(("Worker ", "Official timeout")):
                result = evaluate_pair(official, utils, sql, gold, db, 0)
            if result.get("execution_error", "").startswith("Worker "):
                raise RuntimeError(result["execution_error"])
            return result

        check = evaluate(gold)
        rewards = None
        statuses = []
        if check.get("res") == 1 and check.get("gold_executed"):
            rewards = []
            for candidate in candidates:
                if candidate is None:
                    rewards.append(0)
                    statuses.append("invalid_or_truncated")
                    continue
                result = evaluate(candidate)
                if result.get("prediction_executed") and not result.get("gold_executed"):
                    rewards = None
                    statuses.append("gold_failed")
                    break
                rewards.append(int(result["res"] == 1))
                statuses.append("correct" if rewards[-1] else
                                "wrong" if result.get("prediction_executed") else "execution_failed")
        print(json.dumps([rewards, statuses]), flush=True)


def rollout(model, tokenizer, prefix, settings, torch):
    with torch.no_grad():
        sequences = model.generate(prefix, attention_mask=torch.ones_like(prefix),
                                   generation_config=settings)
    candidates = []
    for sequence in sequences:
        response = sequence[prefix.shape[-1]:]
        try:
            candidate = extract_sql(tokenizer.decode(response, skip_special_tokens=True))
        except ValueError:
            candidate = None
        if len(response) == settings.max_new_tokens and int(response[-1]) not in settings.eos_token_id:
            candidate = None
        candidates.append(candidate)
    return sequences, candidates


def update(model, sequences, prefix_length, rewards, eos_ids, optimizer, torch):
    # One policy step per fresh group. At ratio=1 the clipped GRPO gradient is
    # the advantage-weighted log probability gradient. Dropout stays off, and
    # rollout and update use the same temperature and full sampling support.
    scores = torch.tensor(rewards, dtype=torch.float32, device=sequences.device)
    advantages = (scores - scores.mean()) / (scores.std(unbiased=False) + 1e-4)
    optimizer.zero_grad(set_to_none=True)
    losses = []
    for sequence, advantage in zip(sequences, advantages):
        response = sequence[prefix_length:]
        ends = torch.isin(response, eos_ids).nonzero()
        end = prefix_length + int(ends[0].item()) + 1 if ends.numel() else len(sequence)
        logits = model(sequence[None, :end - 1], use_cache=False,
                       logits_to_keep=end - prefix_length).logits
        logits = logits[0].float() / TEMPERATURE
        log_probs = logits.log_softmax(-1).gather(1, sequence[prefix_length:end, None]).squeeze(1)
        loss = -advantage * log_probs.mean() / len(rewards)
        loss.backward()
        losses.append(loss.detach())
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return float(torch.stack(losses).sum()), float(norm)


def main():
    if sys.argv[1:] == ["--reward-worker"]:
        reward_worker()
        return

    import torch
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, GenerationConfig, set_seed

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int, help="Limit prompts for a smoke run")
    parser.add_argument("--resume-adapter", type=Path, help="Start after a saved adapter-N checkpoint")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((ROUND2 / "a2_minidev/generation_manifest.json").read_text())
    for name, key in [("adapter_model.safetensors", "adapter_sha256"),
                      ("adapter_config.json", "adapter_config_sha256")]:
        if file_digest(SOURCE / name) != manifest[key]:
            raise ValueError(f"Source adapter hash mismatch: {name}")
    source = SOURCE
    offset = 0
    prior = None
    if args.resume_adapter:
        source = args.resume_adapter.resolve(strict=True)
        label, _, suffix = source.name.partition("-")
        if label != "adapter" or not suffix.isdecimal() or int(suffix) < 1:
            parser.error("--resume-adapter must point to an adapter-N checkpoint")
        offset = int(suffix)
        prior = json.loads((source.parent / "manifest.json").read_text())
        config = json.loads((source / "adapter_config.json").read_text())
        if (prior.get("original_adapter_sha256", prior["source_adapter_sha256"]) != manifest["adapter_sha256"]
                or prior["base_revision"] != REVISION
                or config["base_model_name_or_path"] != MODEL or config["revision"] != REVISION):
            raise ValueError("Resume adapter does not match the original training run")
    source_hash = file_digest(source / "adapter_model.safetensors")
    rollout_seed = 42 + offset
    set_seed(rollout_seed)
    tokenizer = AutoTokenizer.from_pretrained(source)
    split, _, _, _ = read_inputs(tokenizer, 3072)
    rows = split["train"]
    random.Random(42).shuffle(rows)
    epoch_ids = [row["sample_id"] for row, _ in rows]
    epoch_size = len(epoch_ids)
    if prior is not None:
        if prior["train_ids"] != epoch_ids or offset >= epoch_size:
            raise ValueError("Resume checkpoint must be inside the original full training order")
    rows = rows[offset:]
    if args.limit:
        rows = rows[:args.limit]
    end_index = offset + len(rows)
    write_json(out / "manifest.json", {
        "source": str(source), "source_adapter_sha256": source_hash,
        "original_adapter_sha256": manifest["adapter_sha256"],
        "epoch_size": epoch_size, "completed_before_run": offset,
        "end_index": end_index, "rollout_seed": rollout_seed,
        "base_revision": REVISION, "strategy": "online GRPO, one update per fresh group",
        "epochs": 1, "seed": 42, "group_size": GROUP_SIZE, "temperature": TEMPERATURE,
        "learning_rate": LEARNING_RATE, "context_limit": 3072, "max_new_tokens": 512,
        "top_p": 1.0, "kl_coefficient": 0.0, "entrypoint_sha256": file_digest(Path(__file__)),
        "train_ids": epoch_ids,
        "validation_ids": [row["sample_id"] for row, _ in split["validation"]],
    })
    print(f"Prepared prompts {offset + 1}–{end_index}/{epoch_size} and "
          f"{len(split['validation'])} held-out examples", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16),
        device_map={"": 0}, attn_implementation="sdpa",
    )
    base = prepare_model_for_kbit_training(
        base, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
    model = PeftModel.from_pretrained(base, source, is_trainable=True)
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in name for name, _ in trainable):
        raise RuntimeError("Expected only the loaded LoRA parameters to be trainable")
    optimizer = torch.optim.AdamW((p for _, p in trainable), lr=LEARNING_RATE, weight_decay=0)
    eos = sorted({tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|eot_id|>")})
    eos_ids = torch.tensor(eos, device=model.device)
    settings = GenerationConfig(
        do_sample=True, num_return_sequences=GROUP_SIZE, temperature=TEMPERATURE,
        top_k=0, top_p=1.0, max_new_tokens=512, use_cache=True, eos_token_id=eos,
        pad_token_id=tokenizer.eos_token_id,
    )
    started = time.monotonic()
    updates = mixed = correct = scored = skipped = 0
    with subprocess.Popen(
        [str(ROOT / ".venv/bin/python"), __file__, "--reward-worker"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    ) as worker, (out / "groups.jsonl").open("w", buffering=1) as log:
        try:
            for index, (row, feature) in enumerate(rows, offset + 1):
                prefix_length = next(i for i, label in enumerate(feature["labels"]) if label != -100)
                prefix = torch.tensor([feature["input_ids"][:prefix_length]], device=model.device)
                model.eval()
                sequences, candidates = rollout(model, tokenizer, prefix, settings, torch)
                worker.stdin.write(json.dumps([row["database_path"], row["target_sql"], candidates]) + "\n")
                worker.stdin.flush()
                reply = worker.stdout.readline()
                if not reply:
                    raise RuntimeError(f"SQL reward worker exited with status {worker.wait()}")
                rewards, statuses = json.loads(reply)
                metrics = {"index": index, "sample_id": row["sample_id"], "rewards": rewards,
                           "statuses": statuses, "elapsed_seconds": round(time.monotonic() - started, 2)}
                if rewards is None:
                    skipped += 1
                else:
                    scored += len(rewards)
                    correct += sum(rewards)
                    if min(rewards) != max(rewards):
                        mixed += 1
                        model.train()
                        for layer in model.modules():
                            if isinstance(layer, torch.nn.Dropout):
                                layer.eval()
                        metrics["loss"], metrics["grad_norm"] = update(
                            model, sequences, prefix.shape[-1], rewards, eos_ids, optimizer, torch)
                        updates += 1
                log.write(json.dumps(metrics) + "\n")
                if index % 100 == 0:
                    path = out / f"adapter-{index}"
                    model.save_pretrained(path)
                    tokenizer.save_pretrained(path)
                if index == offset + 1 or index % 10 == 0 or index == end_index:
                    print(f"{index}/{epoch_size} prompts, {updates} updates this run, "
                          f"{metrics['elapsed_seconds']}s elapsed", flush=True)
        finally:
            worker.stdin.close()
    if updates == 0:
        raise RuntimeError("No policy updates: all prompt groups had tied or missing rewards")
    model.save_pretrained(out / "final_adapter")
    tokenizer.save_pretrained(out / "final_adapter")
    final_hash = file_digest(out / "final_adapter/adapter_model.safetensors")
    if final_hash == source_hash:
        raise RuntimeError("The saved adapter did not change")
    write_json(out / "summary.json", {
        "prompts": len(rows), "epoch_prompts_completed": end_index, "updates": updates, "mixed_groups": mixed, "skipped": skipped,
        "scored_candidates": scored, "correct_candidates": correct, "adapter_sha256": final_hash,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "peak_cuda_mib": round(torch.cuda.max_memory_reserved() / 2**20),
    })


if __name__ == "__main__":
    main()
