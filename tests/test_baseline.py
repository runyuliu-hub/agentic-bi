"""CPU-only checks: no model downloads, torch imports, inference, or SQL execution."""
import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from agentic_bi import baseline as b


def sample(number):
    return {"sample_id": f"sample_{number}", "question_id": number, "db_id": "example",
            "question": f"How many people in group {number}?", "schema_text": "people(id INTEGER)",
            "evidence": "", "database_path": "example.sqlite",
            "target_sql": "SELECT count(*) FROM people", "SQL": "SELECT count(*) FROM people"}


def prompt(fields):
    assert set(fields) == {"question", "schema_text", "evidence"}
    return "\n".join(fields.values())


def inputs():
    rows = [sample(1), sample(2)]
    return b.prepare_baseline_inputs(rows[::-1], prompt, rows, expected_count=2)


def test_order_and_gold_isolation():
    prepared = inputs()
    assert [r["question_id"] for r in prepared] == [2, 1]
    assert [r["mini_dev_index"] for r in prepared] == [1, 0]
    assert [r["sample_index"] for r in prepared] == [0, 1]
    assert all("SQL" not in r and "target_sql" not in r for r in prepared)
    rows = [sample(1)]
    before = b.prepare_baseline_inputs(rows, prompt, rows)
    rows[0].update(SQL="SECRET_GOLD_A", target_sql="SECRET_GOLD_B")
    assert b.prepare_baseline_inputs(rows, prompt, rows) == before


def test_invalid_inputs():
    rows = [sample(1)]
    with pytest.raises(ValueError, match="Expected"):
        b.prepare_baseline_inputs(rows, prompt, rows, expected_count=50)
    broken = {k: v for k, v in rows[0].items() if k != "schema_text"}
    with pytest.raises(ValueError, match="lacks fields"):
        b.prepare_baseline_inputs([broken], prompt, rows)
    with pytest.raises(ValueError, match="mapping mismatch"):
        b.prepare_baseline_inputs([{**rows[0], "db_id": "wrong"}], prompt, rows)
    with pytest.raises(ValueError, match="Duplicate or unknown"):
        b.prepare_baseline_inputs(rows * 2, prompt, rows)
    with pytest.raises(ValueError, match="Empty prompt"):
        b.prepare_baseline_inputs(rows, lambda _: "", rows)
    with pytest.raises(ValueError, match="leakage"):
        b.prepare_baseline_inputs(rows, lambda _: "SELECT count(*) FROM people", rows)


class FakeTokenizer:
    model_max_length = 10**30

    def __init__(self, token_count):
        self.token_count = token_count

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == {"tokenize": True, "add_generation_prompt": True, "truncation": False}
        assert messages == [{"role": "user", "content": "test prompt"}]
        return list(range(self.token_count))


def test_context_boundary_and_model_change():
    config = b.BaselineConfig(max_new_tokens=12, context_limit=100)
    model = SimpleNamespace(max_position_embeddings=100)
    assert not b.context_report("test prompt", FakeTokenizer(88), model, config)["context_exceeded"]
    assert b.context_report("test prompt", FakeTokenizer(89), model, config)["context_exceeded"]
    config = b.BaselineConfig(context_limit=None)
    report = b.context_report("test prompt", FakeTokenizer(9000),
                              SimpleNamespace(max_position_embeddings=131072), config)
    assert report["context_limit"] == 131072 and not report["context_exceeded"]
    tokenizer = FakeTokenizer(9000)
    tokenizer.model_max_length = 8192
    assert b.context_report("test prompt", tokenizer,
                            SimpleNamespace(max_position_embeddings=131072), config)["context_exceeded"]


@pytest.mark.parametrize("raw,expected", [
    ("SELECT 1;", "SELECT 1;"),
    ("SQL: SELECT 1", "SELECT 1"),
    ("Here is the query:\n```sql\nSELECT ';' AS value;\n```", "SELECT ';' AS value;"),
    ("WITH t AS (SELECT 1) SELECT * FROM t;", "WITH t AS (SELECT 1) SELECT * FROM t;"),
])
def test_extract_sql(raw, expected):
    assert b.extract_sql(raw) == expected


@pytest.mark.parametrize("raw", ["", "I cannot answer", "DROP TABLE people;",
                                "SELECT 1; SELECT 2;", "SELECT 1; explanation",
                                "```sql\nSELECT 1", "SELECT 'unclosed",
                                "```sql\nSELECT 1;\n```\n```sql\nSELECT 2;\n```"])
def test_malformed_outputs(raw):
    with pytest.raises(ValueError):
        b.extract_sql(raw)


def test_opt_in_before_dependencies():
    with pytest.raises(RuntimeError, match="disabled"):
        b.load_baseline_model(b.BaselineConfig())
    with pytest.raises(RuntimeError, match="disabled"):
        b.run_baseline([], {}, ".", "unused")


def test_context_skip_and_error_records():
    item = {**inputs()[0], "prompt": "test prompt"}
    runtime = {"config": b.BaselineConfig(max_new_tokens=12, context_limit=100),
               "tokenizer": FakeTokenizer(89), "torch": None,
               "model": SimpleNamespace(config=SimpleNamespace(max_position_embeddings=100))}
    record = b.generate_sql(item, runtime)
    assert record["generation_status"] == "context_exceeded"
    assert record["input_token_count"] == 89 and record["predicted_sql"] is None
    runtime["tokenizer"] = None
    record = b.generate_sql(item, runtime)
    assert record["generation_status"] == "generation_error"
    assert "AttributeError" in record["error_message"]


def test_progressive_mock_serialization_and_overwrite_protection(tmp_path, monkeypatch):
    prepared = inputs()
    config = b.BaselineConfig()
    paths = b.output_paths(tmp_path, "mock_only")

    def fake_generate(item, runtime):
        if item["sample_index"] == 1:
            # The first result must already be on disk before the second starts.
            assert len(paths["predictions"].read_text().splitlines()) == 1
        return {**b.prediction_record(item, config), "is_mock": True,
                "generation_status": "mock_only", "error_message": "No model executed."}

    monkeypatch.setattr(b, "generate_sql", fake_generate)
    runtime = {"config": config, "environment": {"test_only": True}, "eos_token_ids": [0]}
    records, paths = b.run_baseline(prepared, runtime, tmp_path, "mock_only", allow_gpu=True)
    saved = [json.loads(line) for line in paths["predictions"].read_text().splitlines()]
    assert saved == records and all(r["is_mock"] for r in saved)
    assert [r["sample_id"] for r in saved] == [r["sample_id"] for r in prepared]
    before = {name: path.read_bytes() for name, path in paths.items()}
    with pytest.raises(FileExistsError):
        b.run_baseline(prepared, runtime, tmp_path, "mock_only", allow_gpu=True)
    assert before == {name: path.read_bytes() for name, path in paths.items()}
    assert not list(tmp_path.rglob("*metrics*"))


def test_interrupted_run_keeps_completed_rows(tmp_path, monkeypatch):
    def interrupted(item, runtime):
        if item["sample_index"] == 1:
            raise KeyboardInterrupt()
        return {**b.prediction_record(item, runtime["config"]), "is_mock": True,
                "generation_status": "mock_only"}

    monkeypatch.setattr(b, "generate_sql", interrupted)
    runtime = {"config": b.BaselineConfig(), "environment": {}, "eos_token_ids": [0]}
    with pytest.raises(KeyboardInterrupt):
        b.run_baseline(inputs(), runtime, tmp_path, "mock_interrupted", allow_gpu=True)
    paths = b.output_paths(tmp_path, "mock_interrupted")
    assert len(paths["predictions"].read_text().splitlines()) == 1
    assert not paths["summary"].exists()


def test_limits_and_run_names():
    assert len(b.select_inputs(inputs(), 1)) == 1
    for limit in (0, -1):
        with pytest.raises(ValueError):
            b.select_inputs(inputs(), limit)
    with pytest.raises(ValueError):
        b.output_paths(".", "../escape")
    with pytest.raises(ValueError):
        b.BaselineConfig(max_new_tokens=8192)


def test_no_cuda_prevents_model_access(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
    ))
    with pytest.raises(RuntimeError, match="will not fall back to CPU"):
        b.load_baseline_model(b.BaselineConfig(), allow_gpu=True)


@pytest.mark.parametrize("new_tokens,raw,status", [
    ([10, 99], "SELECT 1;", "generated"),
    ([10, 11], "SELECT 1;", "output_limit"),
    ([99], "No query available", "parse_error"),
])
def test_generation_decodes_only_new_tokens(monkeypatch, new_tokens, raw, status):
    """Exercise generation wiring with small Python fakes, never torch or a real model."""
    class FakeInputs(dict):
        def to(self, device):
            assert device == "cuda:0"
            return self

    class Tokenizer:
        model_max_length = 100
        pad_token_id = 99

        def apply_chat_template(self, messages, **kwargs):
            assert messages == [{"role": "user", "content": "test prompt"}]
            assert kwargs["add_generation_prompt"] and not kwargs["truncation"]
            if kwargs.get("return_tensors") == "pt":
                return FakeInputs(input_ids=SimpleNamespace(shape=(1, 3)), attention_mask=[1]*3)
            return [1, 2, 3]

        def decode(self, tokens, **kwargs):
            assert tokens == new_tokens  # Input prompt tokens must not reach the decoder.
            assert kwargs["skip_special_tokens"]
            return raw

    class Output:
        def __getitem__(self, key):
            assert key == (0, slice(3, None))
            return new_tokens

    class Model:
        config = SimpleNamespace(max_position_embeddings=100)
        device = "cuda:0"

        def generate(self, **kwargs):
            settings = kwargs["generation_config"]
            assert settings.do_sample is False and settings.num_beams == 1
            assert settings.max_new_tokens == 2 and settings.eos_token_id == [99]
            return Output()

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(GenerationConfig=SimpleNamespace))
    runtime = {"config": b.BaselineConfig(max_new_tokens=2, context_limit=100),
               "tokenizer": Tokenizer(), "model": Model(), "eos_token_ids": [99],
               "torch": SimpleNamespace(inference_mode=nullcontext,
                                        cuda=SimpleNamespace(synchronize=lambda _: None))}
    record = b.generate_sql({**inputs()[0], "prompt": "test prompt"}, runtime)
    assert record["generation_status"] == status
    assert record["raw_model_output"] == raw
    assert record["generated_token_count"] == len(new_tokens)
    assert record["input_token_count"] == 3
