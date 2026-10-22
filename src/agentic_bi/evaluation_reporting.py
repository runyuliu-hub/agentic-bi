"""Read saved BIRD results for Notebook tables without executing SQL or loading models."""
from __future__ import annotations

import json
from pathlib import Path

from agentic_bi.bird import load_records
from agentic_bi.evaluation import FAILED_SQL, align_samples, sha256


def read_evaluation(directory, *, expected_mode, expected_subset=None, predictions_path=None):
    """Require a completed, internally consistent run of the requested experiment type."""
    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text())
    manifest = json.loads((directory / "manifest.json").read_text())
    integrity = json.loads((directory / "integrity.json").read_text())
    records = load_records(directory / "per_sample.jsonl")
    failures = load_records(directory / "failures.jsonl")
    if summary["mode"] != expected_mode or manifest["mode"] != expected_mode:
        raise ValueError(f"Expected a {expected_mode} run: {directory}")
    if summary["subset"] != manifest["subset"] or (
            expected_subset is not None and summary["subset"] != expected_subset):
        raise ValueError("Saved result subset does not match the selected subset")
    if summary["official_commit"] != manifest["official"]["commit"]:
        raise ValueError("Saved official versions disagree")
    if not summary["sources_and_databases_unchanged"] or not integrity["unchanged"]:
        raise ValueError("Saved run did not pass its integrity checks")
    count = summary["sample_count"]
    if not count == manifest["sample_count"] == len(records):
        raise ValueError("Saved result denominator is inconsistent")
    if [r["sql_idx"] for r in records] != list(range(count)) or len(
            {r["sample_id"] for r in records}) != count:
        raise ValueError("Saved sample identities or ordering are inconsistent")
    if any(r["res"] not in (0, 1) for r in records):
        raise ValueError("Saved official scores must be zero or one")
    if failures != [r for r in records if not r["res"]] or len(failures) != summary["failed_count"]:
        raise ValueError("Saved failure records disagree with per-sample results")
    for level, metric in summary["metrics"].items():
        group = [r for r in records if level == "overall" or r["difficulty"] == level]
        if metric["count"] != len(group) or metric["correct"] != sum(r["res"] for r in group):
            raise ValueError(f"Saved {level} counts disagree with official per-sample scores")
    if predictions_path is not None:
        path = Path(predictions_path).resolve()
        hashes = manifest["source_sha256"]
        # Permit moving an experiment between hosts, while checking the exact prediction bytes.
        candidates = [value for name, value in hashes.items() if Path(name).name == path.name]
        expected = hashes.get(str(path))
        if expected is None and len(candidates) == 1:
            expected = candidates[0]
        if expected is None or sha256(path) != expected:
            raise ValueError("Saved evaluation does not match the selected prediction file")
    return {"directory": directory, "summary": summary, "manifest": manifest,
            "records": records, "failures": failures}


def metric_rows(report):
    """Display saved EX values; do not calculate a replacement SQL score."""
    return [{"Difficulty": level.title(), "Correct": report["summary"]["metrics"][level]["correct"],
             "Examples": report["summary"]["metrics"][level]["count"],
             "EX (%)": report["summary"]["metrics"][level]["ex_percent"]}
            for level in ("overall", "simple", "moderate", "challenging")]


def verify_gold_inputs(dev_samples, report):
    """Check saved Gold predictions against the current Notebook handoff, without executing SQL."""
    if report["summary"]["mode"] != "gold" or report["summary"]["subset"] != "full":
        raise ValueError("Gold input verification requires the full Gold sanity run")
    expected = align_samples(dev_samples, dev_samples)
    if len(expected) != len(report["records"]):
        raise ValueError("Saved Gold run and dev_samples have different lengths")
    for original, saved in zip(expected, report["records"], strict=True):
        for key in ("sample_id", "question_id", "mini_dev_index", "db_id", "difficulty",
                    "gold_sql", "predicted_sql", "generation_status"):
            if original[key] != saved[key]:
                raise ValueError(f"Saved Gold {key} differs from dev_samples: {original['sample_id']}")
    return [{"Sample ID": row["sample_id"], "Mini-Dev Index": row["mini_dev_index"],
             "Database ID": row["db_id"], "Prediction equals Gold": True} for row in expected]


def failure_rows(records, timeout_seconds):
    rows = []
    for record in records:
        error = record.get("execution_error", "")
        timed_out = record.get("deadline_exceeded", False) or "timeout" in error.lower()
        completed = record.get("prediction_executed", False) and record.get("gold_executed", False)
        rows.append({"Sample ID": record["sample_id"], "Mini-Dev Index": record["mini_dev_index"],
                     "Database ID": record["db_id"],
                     "Execution Status": "Passed" if record.get("res") == 1 else "Timeout" if timed_out else
                     "Result mismatch" if completed else "Execution failed",
                     "Error Type": error.partition(":")[0], "Error Message": error,
                     "Phase": record.get("phase", "Unknown"), "Timed Out": timed_out,
                     "Timeout (s/pair)": timeout_seconds,
                     "Elapsed (s)": record["elapsed_seconds"],
                     "Prediction Completed": record.get("prediction_executed", False),
                     "Gold Completed": record.get("gold_executed", False)})
    return rows


def diagnostic_rows(directory, gold_report):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    integrity = json.loads((directory / "integrity.json").read_text())
    if not summary["databases_unchanged"] or not integrity["unchanged"]:
        raise ValueError("Diagnostic database integrity check failed")
    if manifest["failures_sha256"] != sha256(gold_report["directory"] / "failures.jsonl"):
        raise ValueError("Diagnostic belongs to a different failure set")
    if manifest["official"] != gold_report["manifest"]["official"]:
        raise ValueError("Diagnostic and Gold evaluator versions differ")
    records = load_records(directory / "diagnostics.jsonl")
    if len(records) != summary["diagnosed"]:
        raise ValueError("Incomplete diagnostic results")
    # A successful retry must not inherit the original timeout flags or error message.
    return failure_rows([{**r["original"], "execution_error": "", "deadline_exceeded": False,
                          **r["diagnostic_result"]} for r in records],
                        manifest["timeout_seconds"])


def outcome_rows(report):
    """Separate unusable generations from execution failures and result mismatches."""
    records = report["records"]
    usable = [r for r in records if r["generation_status"] in {"generated", "output_limit"}
              and r["predicted_sql"] != FAILED_SQL]
    return [{"Denominator": report["summary"]["sample_count"],
             "Missing predictions": sum(r["generation_status"] == "missing_prediction"
                                        for r in records),
             "Generation failures (including missing)": len(records) - len(usable),
             "Output-limit warnings": sum(r["generation_status"] == "output_limit" for r in records),
             "Execution failures (usable SQL)": sum(
                 not (r["prediction_executed"] and r["gold_executed"]) for r in usable),
             "Result mismatches": sum(r["prediction_executed"] and r["gold_executed"]
                                      and not r["res"] for r in usable),
             "All EX failures": report["summary"]["failed_count"]}]


def experiment_rows(experiments):
    """Keep planned experiments empty and reject Gold sanity results as model accuracy."""
    rows = []
    for name, directory in experiments.items():
        row = {"Experiment": name, "Status": "Not evaluated", "Subset": None,
               "Examples": None, "Overall EX (%)": None, "Timeout (s/pair)": None,
               "SQLite": None, "Result Directory": None}
        if directory is not None:
            report = read_evaluation(directory, expected_mode="baseline")
            row.update({"Status": "Evaluated", "Subset": report["summary"]["subset"],
                        "Examples": report["summary"]["sample_count"],
                        "Overall EX (%)": report["summary"]["metrics"]["overall"]["ex_percent"],
                        "Timeout (s/pair)": report["manifest"]["timeout_seconds"],
                        "SQLite": report["manifest"]["sqlite"], "Result Directory": str(directory)})
        rows.append(row)
    return rows
