"""Read-only reporting regressions with temporary fixtures, never model experiment results."""
import json

import pytest

from agentic_bi.evaluation import FAILED_SQL, sha256
from agentic_bi.evaluation_reporting import (
    diagnostic_rows,
    experiment_rows,
    failure_rows,
    outcome_rows,
    read_evaluation,
)


@pytest.fixture
def saved_run(tmp_path):
    directory = tmp_path / "test_only_result"
    directory.mkdir()
    prediction = tmp_path / "test_only_predictions.jsonl"
    prediction.write_text("test-only fingerprint fixture\n")
    records = [{"sql_idx": i, "sample_id": f"test_{i}", "difficulty": "moderate", "res": 1}
               for i in range(2)]
    metrics = {level: {"count": count, "correct": count, "ex_percent": 100 if count else None}
               for level, count in [("overall", 2), ("simple", 0), ("moderate", 2), ("challenging", 0)]}
    summary = {"mode": "baseline", "subset": "smoke", "official_commit": "test-only",
               "sample_count": 2, "failed_count": 0, "sources_and_databases_unchanged": True,
               "metrics": metrics}
    manifest = {"mode": "baseline", "subset": "smoke", "sample_count": 2,
                "official": {"commit": "test-only"}, "timeout_seconds": 30, "sqlite": "test-only",
                "source_sha256": {str(prediction): sha256(prediction)}}
    for name, value in [("summary.json", summary), ("manifest.json", manifest),
                        ("integrity.json", {"unchanged": True})]:
        (directory / name).write_text(json.dumps(value))
    (directory / "per_sample.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (directory / "failures.jsonl").write_text("")
    return directory, prediction


def test_model_report_rejects_wrong_mode_subset_and_prediction_bytes(saved_run):
    directory, prediction = saved_run
    report = read_evaluation(directory, expected_mode="baseline", expected_subset="smoke",
                             predictions_path=prediction)
    assert report["summary"]["sample_count"] == 2
    with pytest.raises(ValueError, match="gold run"):
        read_evaluation(directory, expected_mode="gold")
    with pytest.raises(ValueError, match="subset"):
        read_evaluation(directory, expected_mode="baseline", expected_subset="full")
    prediction.write_text("changed test-only fixture\n")
    with pytest.raises(ValueError, match="prediction file"):
        read_evaluation(directory, expected_mode="baseline", predictions_path=prediction)


def test_partial_result_is_not_displayed_as_completed(saved_run):
    directory, _ = saved_run
    (directory / "per_sample.jsonl").write_text("")
    with pytest.raises(ValueError, match="denominator"):
        read_evaluation(directory, expected_mode="baseline")


def test_unrun_experiments_have_no_accuracy_and_gold_is_rejected(saved_run):
    directory, _ = saved_run
    assert experiment_rows({"Unrun": None})[0]["Overall EX (%)"] is None
    assert experiment_rows({"Unrun": None})[0]["Status"] == "Not evaluated"
    for name in ("summary.json", "manifest.json"):
        path = directory / name
        value = json.loads(path.read_text())
        value["mode"] = "gold"
        path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="baseline run"):
        experiment_rows({"Llama": directory})


def test_generation_and_execution_failures_keep_the_saved_denominator():
    records = [
        {"generation_status": "missing_prediction", "predicted_sql": FAILED_SQL},
        {"generation_status": "generation_error", "predicted_sql": FAILED_SQL},
        {"generation_status": "generated", "predicted_sql": "SELECT 1", "res": 0,
         "prediction_executed": False, "gold_executed": False},
        {"generation_status": "output_limit", "predicted_sql": "SELECT 2", "res": 0,
         "prediction_executed": True, "gold_executed": True},
    ]
    row = outcome_rows({"records": records, "summary": {"sample_count": 4, "failed_count": 4}})[0]
    assert row["Denominator"] == 4
    assert row["Generation failures (including missing)"] == 2
    assert row["Missing predictions"] == 1
    assert row["Execution failures (usable SQL)"] == 1
    assert row["Result mismatches"] == 1
    assert row["Output-limit warnings"] == 1


def test_timeout_display_preserves_error_and_execution_phase():
    row = {"sample_id": "test_1", "mini_dev_index": 1, "db_id": "test_only",
           "execution_error": "OperationalError: interrupted", "deadline_exceeded": True,
           "phase": "gold", "elapsed_seconds": 120.1,
           "prediction_executed": True, "gold_executed": False}
    displayed = failure_rows([row], 120)[0]
    assert displayed["Execution Status"] == "Timeout"
    assert displayed["Error Type"] == "OperationalError"
    assert displayed["Error Message"] == row["execution_error"]
    assert displayed["Phase"] == "gold" and displayed["Prediction Completed"]
    assert displayed["Timeout (s/pair)"] == 120


def test_successful_retry_does_not_inherit_original_timeout(tmp_path):
    original = {"sample_id": "test_1", "mini_dev_index": 1, "db_id": "test_only",
                "execution_error": "OperationalError: interrupted", "deadline_exceeded": True,
                "res": 0, "phase": "prediction", "elapsed_seconds": 30.0}
    gold = tmp_path / "gold"
    gold.mkdir()
    (gold / "failures.jsonl").write_text(json.dumps(original) + "\n")
    retry = tmp_path / "retry"
    retry.mkdir()
    official = {"commit": "test-only"}
    for name, value in [
        ("manifest.json", {"timeout_seconds": 300, "official": official,
                           "failures_sha256": sha256(gold / "failures.jsonl")}),
        ("summary.json", {"databases_unchanged": True, "diagnosed": 1}),
        ("integrity.json", {"unchanged": True}),
    ]:
        (retry / name).write_text(json.dumps(value))
    result = {"res": 1, "prediction_executed": True, "gold_executed": True,
              "phase": "gold", "elapsed_seconds": 150.0}
    (retry / "diagnostics.jsonl").write_text(json.dumps({
        "original": original, "diagnostic_result": result,
    }) + "\n")
    row = diagnostic_rows(retry, {"directory": gold, "manifest": {"official": official}})[0]
    assert row["Execution Status"] == "Passed"
    assert not row["Timed Out"]
    assert row["Error Message"] == ""
    assert row["Prediction Completed"] and row["Gold Completed"]
