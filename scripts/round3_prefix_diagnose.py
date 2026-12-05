"""Compare raw greedy generations before changing the Prefix training recipe."""
import json
from pathlib import Path

import torch
from peft import PeftModel, prepare_model_for_kbit_training
from safetensors.torch import load_file
from transformers import AutoTokenizer

from agentic_bi.baseline import extract_sql
from round2_preflight import MODEL, REVISION
from round3_prefix_model import enable_single_gpu_cache, load_base

enable_single_gpu_cache()
out = Path("results/round3_prefix_tuning")
tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
tokenizer.pad_token = tokenizer.eos_token
rows = [json.loads(line) for line in (out / "validation-470.jsonl").read_text().splitlines()][:3]
frozen = {row["sample_id"]: row for row in map(json.loads, Path("results/round2/a2_minidev/inputs.jsonl").open())}
# Use frozen Schema V2 Mini-Dev prompts without gold for this generation diagnostic.
prompts = list(frozen.values())[:3]

@torch.inference_mode()
def generate(model, name):
    for row in prompts:
        ids = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}],
            add_generation_prompt=True, return_tensors="pt").cuda()
        answer = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
            max_new_tokens=160, do_sample=False, use_cache=True, pad_token_id=tokenizer.pad_token_id)
        raw = tokenizer.decode(answer[0, ids.shape[-1]:], skip_special_tokens=True)
        try:
            sql = extract_sql(raw)
        except ValueError:
            sql = None
        record = {"variant": name, "sample_id": row["sample_id"], "raw": raw, "sql": sql}
        print(json.dumps(record), flush=True)

base = prepare_model_for_kbit_training(load_base(), use_gradient_checkpointing=False).eval()
generate(base, "base")
seed_text = ("Translate the question into a single executable SQLite query using the provided database schema and evidence. "
             "Return only the SQL query. Use the exact table and column names from the schema.")
ids = tokenizer(seed_text, return_tensors="pt").input_ids[:, :32].cuda()
assert ids.shape[-1] == 32
with torch.inference_mode():
    cache = base(input_ids=ids, use_cache=True, logits_to_keep=1).past_key_values
    seed_kv = torch.stack([x for layer in cache.layers for x in (layer.keys, layer.values)])
    seed_kv = seed_kv.permute(1, 3, 0, 2, 4).reshape(32, -1).clone()
    print(json.dumps({"actual_kv_std": seed_kv.float().std().item()}), flush=True)
model = PeftModel.from_pretrained(base, str(out / "checkpoints/checkpoint-470")).eval()
weight = model.prompt_encoder.default.embedding.weight
generate(model, "trained_step470")
with torch.no_grad():
    # Compare initialization scale and base-derived KV warm start independently.
    torch.manual_seed(42)
    weight.normal_(mean=0, std=0.02)
generate(model, "small_random")
with torch.no_grad():
    weight.copy_(seed_kv)
generate(model, "base_kv")
