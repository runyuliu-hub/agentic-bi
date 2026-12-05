"""Direct, unprojected per-layer K/V prefix for the pinned Llama GQA model."""
import json
from pathlib import Path

import torch
from peft import PrefixTuningConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, set_seed

from round2_preflight import MODEL, REVISION


def enable_single_gpu_cache():
    # PEFT 0.17.1 uses the removed DynamicCache.key_cache API for layer placement.
    # All layers and prefix tensors already reside on cuda:0 in this experiment.
    import peft.peft_model as implementation
    original = implementation.map_cache_to_layer_device_map
    def map_cache(model, cache):
        if set(getattr(model, "hf_device_map", {}).values()) in ({0}, {"cuda:0"}):
            assert all(layer.keys.device.index == layer.values.device.index == 0 for layer in cache.layers)
            return
        return original(model, cache)
    implementation.map_cache_to_layer_device_map = map_cache


def load_base():
    return AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, dtype=torch.bfloat16,
        device_map={"": 0}, attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16))


def checkpoint_prefix_layers(base):
    """Recompute decoder activations against the original per-layer prefix."""
    from copy import copy
    from functools import wraps
    from torch.utils.checkpoint import checkpoint

    def wrap(layer, index):
        forward = layer.forward

        @wraps(forward)
        def call(*args, **kwargs):
            cache = kwargs.get("past_key_values")
            if not layer.training or not torch.is_grad_enabled() or cache is None:
                return forward(*args, **kwargs)

            def recompute(*inputs):
                # Cache updates replace keys and values on the layer object.
                local_cache = copy(cache)
                local_cache.layers = cache.layers.copy()
                local_cache.layers[index] = copy(cache.layers[index])
                return forward(*inputs, **(kwargs | {"past_key_values": local_cache}))

            return checkpoint(recompute, *args, use_reentrant=False)

        layer.forward = call

    for index, layer in enumerate(base.model.layers):
        wrap(layer, index)


def load_prefix():
    set_seed(42)
    base = prepare_model_for_kbit_training(load_base(), use_gradient_checkpointing=False)
    base.config.use_cache = False
    cfg = base.config
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    instruction = (
        "Translate the question into a single executable SQLite query using the provided database schema and evidence. "
        "Return only the SQL query. Use the exact table and column names from the schema."
    )
    ids = tokenizer(instruction, return_tensors="pt").input_ids[:, :32].to(base.device)
    if ids.shape[-1] != 32:
        raise ValueError("Expected 32 initialization tokens")
    with torch.no_grad():
        cache = base(input_ids=ids, use_cache=True, logits_to_keep=1).past_key_values
        states = torch.stack([state for layer in cache.layers for state in (layer.keys, layer.values)])
        initial_prefix = states.permute(1, 3, 0, 2, 4).reshape(32, -1)
    model = get_peft_model(base, PrefixTuningConfig(task_type=TaskType.CAUSAL_LM,
        revision=REVISION, num_virtual_tokens=32, prefix_projection=False,
        num_layers=cfg.num_hidden_layers, num_attention_heads=cfg.num_key_value_heads,
        token_dim=cfg.num_key_value_heads * (cfg.hidden_size // cfg.num_attention_heads)))
    trainable = [n for n,p in model.named_parameters() if p.requires_grad]
    assert trainable == ["prompt_encoder.default.embedding.weight"], trainable
    with torch.no_grad():
        model.prompt_encoder.default.embedding.weight.copy_(initial_prefix)
    checkpoint_prefix_layers(base)
    return model


def smoke(rows, tokenizer, out):
    from agentic_bi.finetune import ResponseOnlyCollator
    from peft import PeftModel
    from tempfile import TemporaryDirectory
    model = load_prefix().train()
    encoder = model.prompt_encoder.default.embedding.weight
    cache = model.get_prompt(1)
    assert len(cache.layers) == 32
    assert all(tuple(layer.keys.shape) == tuple(layer.values.shape) == (1,8,32,128) for layer in cache.layers)
    collate = ResponseOnlyCollator(tokenizer.pad_token_id)
    opt = torch.optim.AdamW([encoder], lr=1e-4)
    losses = []
    assert all(layer.training for layer in model.get_base_model().model.layers)
    for feature in [rows[0][1], max((f for _,f in rows), key=lambda f: len(f["input_ids"]))]:
        inputs = {k:v.cuda() for k,v in collate([feature]).items()}
        before = encoder.detach().clone()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**inputs).loss
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(encoder.grad).all() and encoder.grad.norm() > 0
        opt.step()
        opt.zero_grad()
        assert not torch.equal(before, encoder)
        losses.append(loss.item())
        print("Smoke forward/backward/optimizer passed", inputs["input_ids"].shape[-1], flush=True)
    feature = rows[0][1]
    start = next(i for i,v in enumerate(feature["labels"]) if v != -100)
    ids = torch.tensor([feature["input_ids"][:start]],device="cuda")
    def generate(m):
        with torch.inference_mode():
            return m.eval().generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                do_sample=False, max_new_tokens=128, use_cache=True, pad_token_id=tokenizer.pad_token_id)
    answer = generate(model)
    from agentic_bi.baseline import extract_sql
    extract_sql(tokenizer.decode(answer[0, start:], skip_special_tokens=True))
    trainable,total = model.get_nb_trainable_parameters()
    with TemporaryDirectory(dir=out) as tmp:
        model.save_pretrained(tmp)
        del model, encoder, before, loss, opt, cache
        torch.cuda.empty_cache()
        base = prepare_model_for_kbit_training(load_base(),use_gradient_checkpointing=False)
        restored = PeftModel.from_pretrained(base,tmp)
        assert torch.equal(generate(restored),answer)
    report = dict(losses=losses, trainable=trainable,total=total,trainable_percent=100*trainable/total,
        generated=tokenizer.decode(answer[0,start:]),peak_bytes=torch.cuda.max_memory_allocated(),
        kv_shape=[1,8,32,128], adapter_reload_matches=True)
    (out/"smoke.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)
