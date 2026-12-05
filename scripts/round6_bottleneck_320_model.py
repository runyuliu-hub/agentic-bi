"""Sequential residual bottlenecks on the outputs of frozen Llama decoder layers."""
from pathlib import Path
import gc
import json

import torch
from torch import nn
from safetensors.torch import load_file, save_file
from peft import prepare_model_for_kbit_training
from transformers import set_seed

from round2_preflight import MODEL, REVISION
from round3_prefix_model_warmstart import load_base
from agentic_bi.finetune import ResponseOnlyCollator, write_json

CONFIG = dict(method="sequential_bottleneck", model_id=MODEL, revision=REVISION,
              placement="after_decoder_layer", width=320, activation="gelu", up_init="zeros")


class Bottleneck(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.down = nn.Linear(hidden, CONFIG["width"])
        self.up = nn.Linear(CONFIG["width"], hidden)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, hidden):
        delta = self.up(torch.nn.functional.gelu(self.down(hidden.to(self.down.weight.dtype))))
        return hidden + delta.to(hidden.dtype)


def adapt_output(layer, inputs, output):
    return layer.bottleneck(output)


def attach(base):
    base.requires_grad_(False)
    for layer in base.model.layers:
        layer.bottleneck = Bottleneck(base.config.hidden_size).to(layer.input_layernorm.weight.device)
        layer.register_forward_hook(adapt_output)
    return base


def load_model():
    set_seed(42)
    base = prepare_model_for_kbit_training(load_base(), use_gradient_checkpointing=False)
    base.config.use_cache = False
    return attach(base)


def weights(model):
    return {k: p for k, p in model.named_parameters() if ".bottleneck." in k}


def save_adapter(model, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    save_file({k: p.detach().cpu().contiguous() for k, p in weights(model).items()},
              str(directory / "adapter_model.safetensors"))
    write_json(directory / "adapter_config.json", CONFIG)


def restore(model, directory):
    directory = Path(directory)
    if json.loads((directory / "adapter_config.json").read_text()) != CONFIG:
        raise ValueError("Incompatible adapter configuration")
    saved = load_file(str(directory / "adapter_model.safetensors"))
    params = weights(model)
    if params.keys() != saved.keys():
        raise ValueError("Incomplete bottleneck checkpoint")
    with torch.no_grad():
        for key, param in params.items():
            param.copy_(saved[key])
    return model


def smoke(rows, tokenizer, out):
    model = load_model()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = weights(model)
    assert set(params) == {k for k, p in model.named_parameters() if p.requires_grad}
    assert len(params) == 4 * model.config.num_hidden_layers
    collate = ResponseOnlyCollator(tokenizer.pad_token_id)
    opt = torch.optim.AdamW(params.values(), lr=1e-4)
    losses = []
    features = [rows[0][1], max((f for _, f in rows), key=lambda f: len(f["input_ids"]))]
    for feature in features:
        model.train()
        batch = {k: v.cuda() for k, v in collate([feature]).items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**batch).loss
        loss.backward()
        assert torch.isfinite(loss) and all(p.grad is not None and p.grad.isfinite().all() for p in params.values())
        before = model.model.layers[0].bottleneck.up.weight.detach().clone()
        opt.step()
        assert not torch.equal(before, model.model.layers[0].bottleneck.up.weight)
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
    tokens = batch["input_ids"][:, :32]
    model.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        expected = model(tokens, logits_to_keep=1).logits.detach().cpu()
    checkpoint = out / "smoke_adapter"
    save_adapter(model, checkpoint)
    count = sum(p.numel() for p in params.values())
    del model, opt, params, loss, batch
    gc.collect()
    torch.cuda.empty_cache()
    fresh = restore(load_model(), checkpoint).eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        actual = fresh(tokens, logits_to_keep=1).logits.cpu()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    write_json(out / "smoke.json", {"losses": losses, "trainable": count,
        "reload_logits_equal": True, "tested_lengths": [len(f["input_ids"]) for f in features]})
