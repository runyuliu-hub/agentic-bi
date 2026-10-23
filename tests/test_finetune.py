from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from agentic_bi.finetune import (
    FinetuneConfig,
    build_prompt,
    pad_features,
    prepare_run,
    prepare_training_records,
    split_by_database,
    tokenize_records,
    training_contract,
    validate_checkpoint,
)


def metadata():
    return [{"db_id": db_id, "question": "How many people?", "SQL": "SELECT COUNT(*) FROM people",
             "evidence": "", "sample_id": f"train_{index}"}
            for index, db_id in enumerate(("one", "two", "three", "four"))]


def databases(root):
    for row in metadata():
        with sqlite3.connect(root / f"{row['db_id']}.sqlite") as connection:
            connection.execute("CREATE TABLE people (id INTEGER PRIMARY KEY, name TEXT)")


def test_training_schema_join_and_exact_duplicate_audit(tmp_path):
    databases(tmp_path)
    rows = metadata()
    rows += [{**rows[0], "sample_id": "duplicate"},
             {**rows[0], "sample_id": "different_evidence", "evidence": "Different context"}]
    prepared, audit = prepare_training_records(rows, tmp_path, {"heldout"})
    assert len(prepared) == 5
    assert audit == [{"sample_id": "duplicate", "kept_sample_id": "train_0"}]
    assert all(Path(r["database_path"]).is_file() for r in prepared)
    assert "people(id INTEGER PRIMARY KEY, name TEXT)" in prepared[0]["schema_text"]
    assert prepared[0]["target_sql"] not in prepared[0]["prompt"]
    assert "Different context" in prepared[-1]["prompt"]


def test_missing_databases_and_mini_dev_leakage_fail_early(tmp_path):
    with pytest.raises(FileNotFoundError, match="training databases"):
        prepare_training_records(metadata(), tmp_path)
    with pytest.raises(ValueError, match="overlap Mini-Dev"):
        prepare_training_records(metadata(), tmp_path, {"one"})


def test_invalid_training_identity_and_targets(tmp_path):
    databases(tmp_path)
    rows = metadata()
    with pytest.raises(ValueError, match="Conflicting SQL"):
        prepare_training_records([{**rows[0], "target_sql": "SELECT 1"}], tmp_path)
    with pytest.raises(ValueError, match="duplicate training sample_id"):
        prepare_training_records([rows[0], rows[0]], tmp_path)


def test_split_is_reproducible_disjoint_and_input_order_independent(tmp_path):
    databases(tmp_path)
    rows, _ = prepare_training_records(metadata(), tmp_path)
    train, validation = split_by_database(rows, 0.25, 11785)
    assert len(train) == 3 and len(validation) == 1
    assert not ({r["db_id"] for r in train} & {r["db_id"] for r in validation})
    assert (train, validation) == split_by_database(list(reversed(rows)), 0.25, 11785)
    with pytest.raises(ValueError, match="at least two"):
        split_by_database(rows[:1])


class TemplateTokenizer:
    """A deterministic template with an explicit EOS for offline boundary checks."""

    chat_template = "test template"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, truncation):
        assert tokenize and not truncation
        prefix = [1, *messages[0]["content"].encode(), 2]
        if add_generation_prompt:
            return prefix
        return [*prefix, *messages[1]["content"].encode(), 0]


def test_response_labels_preserve_sql_and_eos_and_exclude_overflow():
    tokenizer = TemplateTokenizer()
    records = [
        {"sample_id": "short", "db_id": "a", "prompt": "question", "target_sql": "SELECT 1"},
        {"sample_id": "long", "db_id": "a", "prompt": "x" * 100, "target_sql": "SELECT 2"},
    ]
    features, audit = tokenize_records(records, tokenizer, 20)
    assert len(features) == 1
    prompt_length = audit[0]["prompt_tokens"]
    assert features[0]["labels"][:prompt_length] == [-100] * prompt_length
    assert features[0]["labels"][prompt_length:] == [*b"SELECT 1", 0]
    assert audit[1]["reason"] == "exceeds_max_seq_length" and not audit[1]["kept"]
    with pytest.raises(ValueError, match="No examples fit"):
        tokenize_records(records, tokenizer, 2)


def test_template_boundary_mismatch_is_not_silently_supervised():
    class BrokenTokenizer(TemplateTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            result = super().apply_chat_template(messages, **kwargs)
            if not kwargs["add_generation_prompt"]:
                result[0] = 99
            return result

    with pytest.raises(ValueError, match="isolate assistant"):
        tokenize_records([{"sample_id": "a", "db_id": "a", "prompt": "q", "target_sql": "sql"}],
                         BrokenTokenizer(), 100)


def test_padding_masks_only_padding_even_when_pad_equals_eos():
    rows = [
        {"input_ids": [1, 7, 0], "attention_mask": [1, 1, 1], "labels": [-100, 7, 0]},
        {"input_ids": [1, 0], "attention_mask": [1, 1], "labels": [-100, 0]},
    ]
    batch = pad_features(rows, pad_token_id=0)
    assert batch["input_ids"] == [[1, 7, 0], [1, 0, 0]]
    assert batch["labels"] == [[-100, 7, 0], [-100, 0, -100]]
    assert batch["attention_mask"] == [[1, 1, 1], [1, 1, 0]]
    assert rows[1]["labels"] == [-100, 0]  # No dataset mutation during collation.


def checkpoint_files(run_dir, step=10):
    checkpoint = run_dir / f"checkpoint-{step}"
    checkpoint.mkdir()
    for name in ("adapter_config.json", "adapter_model.safetensors", "optimizer.pt",
                 "scheduler.pt", "rng_state.pth"):
        (checkpoint / name).write_text("fixture, not a real model checkpoint")
    (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": step}))
    return checkpoint


def test_resume_requires_full_state_matching_contract_and_no_final_export(tmp_path):
    run_dir = tmp_path / "experiment"
    contract = {"config": asdict(FinetuneConfig()), "data": "abc"}
    assert prepare_run(run_dir, contract) is None
    with pytest.raises(FileExistsError):
        prepare_run(run_dir, contract)
    checkpoint = checkpoint_files(run_dir)
    assert prepare_run(run_dir, contract, checkpoint) == str(checkpoint)
    with pytest.raises(ValueError, match="changed"):
        prepare_run(run_dir, {**contract, "data": "different"}, checkpoint)
    (run_dir / "final_adapter").mkdir()
    with pytest.raises(FileExistsError, match="already exported"):
        prepare_run(run_dir, contract, checkpoint)
    (checkpoint / "optimizer.pt").unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        validate_checkpoint(checkpoint, run_dir)


def test_checkpoint_must_belong_to_run_and_have_consistent_step(tmp_path):
    checkpoint = checkpoint_files(tmp_path)
    with pytest.raises(ValueError, match="directly under"):
        validate_checkpoint(checkpoint, tmp_path / "other")
    (checkpoint / "trainer_state.json").write_text('{"global_step": 9}')
    with pytest.raises(ValueError, match="disagree"):
        validate_checkpoint(checkpoint, tmp_path)


def test_contract_detects_target_or_split_change_but_allows_database_relocation():
    config = FinetuneConfig()
    rows = [{"sample_id": "a", "database_path": "/host1/a.sqlite", "target_sql": "SELECT 1"}]
    args = (config, rows, {"train": ["a"]}, "revision", TemplateTokenizer(), {"torch": "test"})
    contract = training_contract(*args)
    moved = [{**rows[0], "database_path": "/host2/a.sqlite"}]
    assert contract == training_contract(config, moved, *args[2:])
    changed = [{**rows[0], "target_sql": "SELECT 2"}]
    assert contract != training_contract(config, changed, *args[2:])
    assert contract != training_contract(config, rows, {"validation": ["a"]}, *args[3:])


def test_defaults_two_epochs_and_prompt_matches_existing_notebook():
    assert FinetuneConfig().num_train_epochs == 2
    for changes in ({"run_name": "../escape"}, {"num_train_epochs": 0}, {"save_total_limit": 1}):
        with pytest.raises(ValueError):
            replace(FinetuneConfig(), **changes)
    notebook = json.loads((Path(__file__).parents[1] / "notebooks/agentic_bi_project.ipynb").read_text())
    cell = next(c for c in notebook["cells"] if c["id"] == "fc0fb997")
    function_source = "".join(cell["source"]).split("\nexample_prompt =")[0]
    namespace = {}
    exec(compile(function_source, "baseline_prompt", "exec"), namespace)  # noqa: S102 - local source
    sample = {"schema_text": "people(id INTEGER)", "question": "How many?", "evidence": "hint"}
    assert build_prompt(sample) == namespace["build_text_to_sql_prompt"](sample)
