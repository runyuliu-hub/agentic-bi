"""Zero-shot baseline helpers. Importing this module never loads ML packages or weights."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import sqlite3
import subprocess
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True)
class BaselineConfig:
    model_id: str = "meta-llama/Meta-Llama-3-8B-Instruct"
    revision: str = "main"  # Set an immutable HF commit for exact reproduction.
    load_in_4bit: bool = True
    seed: int = 11785
    max_new_tokens: int = 512
    context_limit: int | None = 8192  # None uses the loaded model/tokenizer limit.
    cuda_device: int = 0

    def __post_init__(self):
        if self.max_new_tokens <= 0 or self.cuda_device < 0:
            raise ValueError("Output token budget must be positive; CUDA index must be nonnegative.")
        if self.context_limit is not None and self.context_limit <= self.max_new_tokens:
            raise ValueError("Context limit must leave room for the prompt and output budget.")


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def prepare_baseline_inputs(samples, prompt_builder, reference_samples, expected_count=None):
    """Keep input order and reference positions; pass only allowed fields to Section 7."""
    if expected_count is not None and len(samples) != expected_count:
        raise ValueError(f"Expected {expected_count} samples, got {len(samples)}.")
    reference = {row["sample_id"]: (i, row) for i, row in enumerate(reference_samples)}
    if len(reference) != len(reference_samples):
        raise ValueError("Duplicate reference sample IDs.")
    prepared, seen = [], set()
    required = ("sample_id", "question_id", "db_id", "question", "schema_text", "evidence",
                "database_path")
    for position, sample in enumerate(samples):
        missing = [key for key in required if key not in sample]
        if missing:
            raise ValueError(f"Sample {position} lacks fields: {missing}")
        sample_id = sample["sample_id"]
        if sample_id in seen or sample_id not in reference:
            raise ValueError(f"Duplicate or unknown sample ID: {sample_id}")
        seen.add(sample_id)
        source_position, original = reference[sample_id]
        if any(sample[key] != original[key] for key in required):
            raise ValueError(f"Sample/reference mapping mismatch: {sample_id}")
        for key in required:
            if key != "question_id" and (not isinstance(sample[key], str)
                                          or (key != "evidence" and not sample[key].strip())):
                raise ValueError(f"Invalid {key} for {sample_id}")
        allowed = {key: sample[key] for key in ("question", "schema_text", "evidence")}
        prompt = prompt_builder(allowed)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Empty prompt for {sample_id}")
        # A second check catches an accidental verbatim answer inside allowed source fields.
        normalized = " ".join(prompt.split()).casefold()
        for key in ("SQL", "target_sql"):
            gold = " ".join(str(sample.get(key, "")).split()).strip().rstrip(";").casefold()
            if gold and gold in normalized:
                raise ValueError(f"Possible verbatim gold SQL leakage in {sample_id}")
        prepared.append({**{key: sample[key] for key in required},
                         "sample_index": position, "mini_dev_index": source_position,
                         "prompt": prompt, "prompt_sha256": digest(prompt)})
    return prepared


def chat_messages(prompt):
    return [{"role": "user", "content": prompt}]


def context_report(prompt, tokenizer, model_config, config):
    """Count the exact chat template, including assistant prefix; never truncate."""
    ids = tokenizer.apply_chat_template(
        chat_messages(prompt), tokenize=True, add_generation_prompt=True, truncation=False,
    )
    model_limit = getattr(model_config, "max_position_embeddings", None)
    if not isinstance(model_limit, int) or model_limit <= 0:
        raise ValueError("Loaded model has no usable max_position_embeddings.")
    tokenizer_limit = getattr(tokenizer, "model_max_length", None)
    # HF uses enormous sentinel values when the tokenizer declares no finite limit.
    if not isinstance(tokenizer_limit, int) or not 0 < tokenizer_limit < 10**9:
        tokenizer_limit = None
    limits = [model_limit]
    limits += [n for n in (tokenizer_limit, config.context_limit) if n is not None]
    effective_limit = min(limits)
    return {"input_token_count": len(ids), "model_context_limit": model_limit,
            "tokenizer_context_limit": tokenizer_limit, "context_limit": effective_limit,
            "reserved_output_tokens": config.max_new_tokens,
            "context_exceeded": len(ids) + config.max_new_tokens > effective_limit}


def load_baseline_model(config, *, allow_gpu=False):
    """Explicit opt-in only. Refuse CPU/offload before any from_pretrained call."""
    if not allow_gpu:
        raise RuntimeError("GPU loading is disabled. Explicitly pass allow_gpu=True on the GPU host.")
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install CUDA-compatible PyTorch on the GPU host before loading.") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; the 8B model will not fall back to CPU.")
    if config.cuda_device >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {config.cuda_device} does not exist.")
    try:
        import accelerate  # noqa: F401
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
        if config.load_in_4bit:
            import bitsandbytes  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "GPU environment needs transformers and accelerate; 4-bit mode also needs bitsandbytes."
        ) from exc
    torch.cuda.set_device(config.cuda_device)
    set_seed(config.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    kwargs = {"revision": config.revision, "trust_remote_code": False,
              "torch_dtype": dtype, "device_map": {"": config.cuda_device}}
    if config.load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            config.model_id, revision=config.revision, trust_remote_code=False,
        )
        if not tokenizer.chat_template:
            raise ValueError("Tokenizer does not provide an official chat template.")
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has no EOS token.")
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(config.model_id, **kwargs)
    except Exception as exc:
        raise RuntimeError(
            "Model loading failed. Check gated-model access via HF login/HF_TOKEN, revision, "
            "GPU memory and package compatibility. No CPU fallback was attempted."
        ) from exc
    if any(parameter.device.type != "cuda" for parameter in model.parameters()):
        raise RuntimeError("Model must be entirely on CUDA; CPU/disk offload is not supported.")
    model.eval()
    eos_ids = [tokenizer.eos_token_id]
    eot_id = tokenizer.get_vocab().get("<|eot_id|>")
    if eot_id is not None and eot_id not in eos_ids:
        eos_ids.append(eot_id)
    versions = {}
    for name in ("torch", "transformers", "accelerate", "bitsandbytes", "huggingface-hub"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"model": model, "tokenizer": tokenizer, "torch": torch, "config": config,
            "eos_token_ids": eos_ids,
            "environment": {"python": platform.python_version(), "packages": versions,
                            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
                            "gpu_total_memory_bytes": torch.cuda.get_device_properties(
                                config.cuda_device).total_memory,
                            "dtype": str(dtype), "device": str(model.device),
                            "resolved_model_revision": getattr(model.config, "_commit_hash", None),
                            "chat_template_sha256": digest(tokenizer.chat_template)}}


def extract_sql(raw):
    """Conservative candidate extraction, NOT SQL validation or a safety boundary."""
    text = raw.strip()
    blocks = re.findall(
        r"```(?:sql|sqlite)?\s*\n?(.*?)```", text, flags=re.IGNORECASE | re.DOTALL,
    )
    if "```" in text:
        if len(blocks) != 1 or text.count("```") != 2:
            raise ValueError("Expected exactly one complete SQL code fence.")
        text = blocks[0].strip()
    text = re.sub(r"^SQL\s*:\s*", "", text, flags=re.IGNORECASE).strip()
    if not re.match(r"^(SELECT|WITH)\b", text, flags=re.IGNORECASE):
        raise ValueError("Response does not start with a SELECT or WITH query.")
    # complete_statement handles semicolons inside quoted literals and comments.
    for i, char in enumerate(text):
        if char == ";" and sqlite3.complete_statement(text[:i + 1]):
            if text[i + 1:].strip():
                raise ValueError("Multiple statements or trailing text; inspect raw output.")
            return text
    if not sqlite3.complete_statement(text + ";"):
        raise ValueError("Incomplete SQL quoting or comment structure.")
    return text


def prediction_record(item, config):
    keys = ("sample_id", "question_id", "db_id", "question", "database_path", "sample_index",
            "mini_dev_index", "prompt_sha256")
    return {**{key: item[key] for key in keys}, "predicted_sql": None, "raw_model_output": "",
            "generation_status": "pending", "input_token_count": None,
            "generation_latency_seconds": 0.0, "error_message": None,
            "context_limit": config.context_limit, "reserved_output_tokens": config.max_new_tokens,
            "context_exceeded": None, "generated_token_count": 0, "is_mock": False}


def generate_sql(item, runtime, *, sample_seed=None):
    """Generate one candidate; keep failures, raw output, and timing without executing SQL."""
    config = runtime["config"]
    record = prediction_record(item, config)
    started = time.perf_counter()
    try:
        model, tokenizer, torch = runtime["model"], runtime["tokenizer"], runtime["torch"]
        report = context_report(item["prompt"], tokenizer, model.config, config)
        record.update(report)
        if report["context_exceeded"]:
            record.update(generation_status="context_exceeded",
                          error_message="Prompt plus reserved output exceeds context; not truncated.")
            return record
        inputs = tokenizer.apply_chat_template(
            chat_messages(item["prompt"]), tokenize=True, add_generation_prompt=True,
            truncation=False, return_tensors="pt", return_dict=True,
        ).to(model.device)
        input_length = inputs["input_ids"].shape[-1]
        if input_length != report["input_token_count"]:
            raise ValueError("Context preflight and generation token lengths differ.")
        from transformers import GenerationConfig
        sampling = {}
        if sample_seed is not None:
            torch.manual_seed(sample_seed)
            sampling = {"temperature": 0.6, "top_p": 0.9}
        settings = GenerationConfig(
            do_sample=sample_seed is not None, num_beams=1, max_new_tokens=config.max_new_tokens,
            repetition_penalty=1.0, use_cache=True,
            eos_token_id=runtime["eos_token_ids"], pad_token_id=tokenizer.pad_token_id, **sampling,
        )
        torch.cuda.synchronize(model.device)
        with torch.inference_mode():
            output = model.generate(**inputs, generation_config=settings)
        torch.cuda.synchronize(model.device)
        new_tokens = output[0, input_length:]
        record["generated_token_count"] = len(new_tokens)
        record["raw_model_output"] = tokenizer.decode(new_tokens, skip_special_tokens=True)
        exhausted = (len(new_tokens) >= config.max_new_tokens
                     and int(new_tokens[-1]) not in runtime["eos_token_ids"])
        try:
            record["predicted_sql"] = extract_sql(record["raw_model_output"])
            record["generation_status"] = "generated"
        except ValueError as exc:
            record.update(generation_status="parse_error", error_message=str(exc))
        if exhausted:
            record.update(generation_status="output_limit",
                          error_message="Output token budget exhausted; candidate may be incomplete.")
    except Exception as exc:  # noqa: BLE001 - retain per-sample failures and continue the run
        record.update(generation_status="generation_error",
                      error_message=f"{type(exc).__name__}: {exc}")
    finally:
        record["generation_latency_seconds"] = round(time.perf_counter() - started, 4)
    return record


def select_inputs(inputs, sample_limit=None):
    if sample_limit is not None and (not isinstance(sample_limit, int) or sample_limit <= 0):
        raise ValueError("sample_limit must be a positive integer or None.")
    selected = list(inputs if sample_limit is None else inputs[:sample_limit])
    if not selected:
        raise ValueError("No baseline inputs selected.")
    return selected


def output_paths(project_root, run_name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_name):
        raise ValueError("Use only letters, numbers, underscores and hyphens for run_name.")
    folder = Path(project_root) / "results"
    return {name: folder / f"{run_name}_{name}.{extension}"
            for name, extension in (("predictions", "jsonl"), ("config", "json"),
                                    ("inputs", "jsonl"), ("summary", "json"))}


def check_output_paths(project_root, run_name):
    paths = output_paths(project_root, run_name)
    existing = [str(path) for path in paths.values() if path.exists()]
    if existing:
        raise FileExistsError(f"Choose a new run name; existing files will not be overwritten: {existing}")
    return paths


def write_jsonl_record(handle, record):
    handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def run_baseline(inputs, runtime, project_root, run_name, sample_limit=None, *, allow_gpu=False):
    """Incremental, exclusive files. Interrupted runs retain their completed JSONL rows."""
    if not allow_gpu:
        raise RuntimeError("Inference is disabled. Explicitly pass allow_gpu=True on the GPU host.")
    selected = select_inputs(inputs, sample_limit)
    paths = check_output_paths(project_root, run_name)
    paths["config"].parent.mkdir(parents=True, exist_ok=True)
    config = runtime["config"]
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=project_root, text=True,
            stderr=subprocess.DEVNULL, timeout=5,
        ).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=project_root, text=True, timeout=5,
        ).strip())
    except (OSError, subprocess.SubprocessError):
        commit, dirty = None, None
    metadata = {"config": asdict(config), "started_at_utc": datetime.now(timezone.utc).isoformat(),
                "number_of_samples": len(selected), "available_samples": len(inputs),
                "sample_ids_in_order": [row["sample_id"] for row in selected],
                "inputs_sha256": digest(selected), "git_commit": commit, "git_dirty": dirty,
                "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "environment": runtime["environment"],
                "quantization": "nf4_double_quant" if config.load_in_4bit else "none",
                "generation": {"do_sample": False, "num_beams": 1, "repetition_penalty": 1.0,
                               "max_new_tokens": config.max_new_tokens, "use_cache": True,
                               "eos_token_ids": runtime["eos_token_ids"]},
                "prompt_source": "Section 7 build_text_to_sql_prompt; user chat role",
                "evaluation_status": "not_evaluated"}
    with paths["config"].open("x", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
    with paths["inputs"].open("x", encoding="utf-8") as handle:
        for item in selected:
            write_jsonl_record(handle, item)
    records = []
    with paths["predictions"].open("x", encoding="utf-8") as handle:
        for i, item in enumerate(selected):
            record = generate_sql(item, runtime)
            write_jsonl_record(handle, record)
            records.append(record)
            print(f"[{i + 1}/{len(selected)}] {item['sample_id']}: {record['generation_status']}")
    summary = {"finished_at_utc": datetime.now(timezone.utc).isoformat(),
               "record_count": len(records),
               "generation_status_counts": dict(Counter(r["generation_status"] for r in records)),
               "evaluation_status": "not_evaluated"}
    with paths["summary"].open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return records, paths
