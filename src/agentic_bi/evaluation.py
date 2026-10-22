"""BIRD format/alignment and safe execution around the unmodified official EX scorer.

No SQL comparison is implemented here. Every per-query score comes from upstream
execute_model/calculate_ex, except killed workers (explicit execution failures).
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import multiprocessing as mp
import os
import platform
import resource
import sqlite3
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from agentic_bi.baseline import write_jsonl_record
from agentic_bi.bird import find_databases, load_records

LEVELS = ("simple", "moderate", "challenging")
SEPARATOR = "\t----- bird -----\t"
# Guaranteed syntax error: blank SQL can accidentally match an empty gold result.
FAILED_SQL = "SELECT FROM"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def validate_reference(raw, reference):
    if len(raw) != 500 or len(reference) != 500:
        raise ValueError("This pipeline requires the original 500-row Mini-Dev, not V2.")
    if len({r["question_id"] for r in raw}) != 500:
        raise ValueError("Duplicate raw question IDs")
    if len({r["sample_id"] for r in reference}) != 500:
        raise ValueError("Duplicate reference sample IDs")
    for i, (original, row) in enumerate(zip(raw, reference, strict=True)):
        if any(row.get(key) != value for key, value in original.items()):
            raise ValueError(f"Raw/prepared mismatch at mini_dev_index={i}")
        if row["sample_id"] != f"mini_dev_{original['question_id']}":
            raise ValueError(f"Unexpected sample ID at {i}")
        if row.get("target_sql") != original["SQL"]:
            raise ValueError(f"Gold SQL mismatch at {i}")
        if row.get("difficulty") not in LEVELS:
            raise ValueError(f"Unknown difficulty at {i}")
        if not isinstance(row["SQL"], str) or not row["SQL"].strip():
            raise ValueError(f"Empty Gold SQL at {i}")
        if any(c in row["SQL"] for c in "\r\n\t"):
            raise ValueError(f"Gold {i} cannot be serialized losslessly as official TSV")


def align_samples(reference, selected, predictions=None):
    """Use selected as denominator; reorder predictions by ID, never by JSONL position."""
    lookup = {r["sample_id"]: (i, r) for i, r in enumerate(reference)}
    if len(lookup) != len(reference) or not selected:
        raise ValueError("Duplicate reference IDs or empty selection")
    selected_ids = [r["sample_id"] for r in selected]
    if len(set(selected_ids)) != len(selected_ids):
        raise ValueError("Duplicate selected IDs")
    pred_by_id = {}
    for pred in predictions or []:
        sid = pred["sample_id"]
        if pred.get("is_mock") is not False:
            raise ValueError(f"Mock/unverified prediction rejected: {sid}")
        if sid in pred_by_id or sid not in selected_ids:
            raise ValueError(f"Duplicate or unexpected prediction: {sid}")
        pred_by_id[sid] = pred
    aligned = []
    for position, sample in enumerate(selected):
        sid = sample["sample_id"]
        if sid not in lookup:
            raise ValueError(f"Unknown sample: {sid}")
        index, gold = lookup[sid]
        for key in ("question_id", "db_id"):
            if sample.get(key) != gold[key]:
                raise ValueError(f"Selected {key} mismatch: {sid}")
        for key in ("SQL", "target_sql", "question", "difficulty"):
            if key in sample and sample[key] != gold[key]:
                raise ValueError(f"Selected {key} mismatch: {sid}")
        if "mini_dev_index" in sample and sample["mini_dev_index"] != index:
            raise ValueError(f"Selected mini_dev_index mismatch: {sid}")
        pred = pred_by_id.get(sid)
        status, error = "gold_sanity", None
        sql = gold["SQL"]
        if predictions is not None:
            sql = FAILED_SQL
            status, error = "missing_prediction", "No prediction row; retained in denominator."
            if pred is not None:
                for key, expected in (("question_id", gold["question_id"]),
                                      ("db_id", gold["db_id"]), ("mini_dev_index", index),
                                      ("sample_index", position)):
                    if pred.get(key) != expected:
                        raise ValueError(f"Prediction {key} mismatch: {sid}")
                status = pred.get("generation_status")
                if status not in {"generated", "output_limit", "parse_error",
                                  "context_exceeded", "generation_error", "pending"}:
                    raise ValueError(f"Unknown generation_status: {sid}: {status}")
                error = pred.get("error_message")
                candidate = pred.get("predicted_sql")
                if status in {"generated", "output_limit"} and isinstance(candidate, str) \
                        and candidate.strip():
                    if SEPARATOR in candidate:
                        raise ValueError(f"Official separator inside prediction: {sid}")
                    sql = candidate
                else:
                    error = error or "No usable SQL candidate; retained in denominator."
        aligned.append({"sql_idx": position, "mini_dev_index": index, "sample_id": sid,
                        "question_id": gold["question_id"], "db_id": gold["db_id"],
                        "difficulty": gold["difficulty"], "gold_sql": gold["SQL"],
                        "predicted_sql": sql, "generation_status": status,
                        "generation_error": error})
    return aligned


def load_official(root):
    lock = json.loads((root / "scripts/bird_evaluation.lock.json").read_text())
    source = root / "data/bird/evaluator" / lock["commit"]
    for name, expected in lock["sha256"].items():
        path = source / name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Missing/changed official source: {path}; run setup_bird_evaluation.py")
    sys.path.insert(0, str(source / "evaluation"))
    try:
        utils = importlib.import_module("evaluation_utils")
        official = importlib.import_module("evaluation_ex")
    finally:
        sys.path.pop(0)
    for module in (utils, official):
        if Path(module.__file__).resolve().parent != (source / "evaluation").resolve():
            raise ValueError("An unrelated evaluation module is already loaded")
    return official, utils, lock


def readonly_connection(db_path, deadline, diagnostics):
    """SQLite enforces read-only access; authorizer also forbids ATTACH and PRAGMA."""
    class ObservedCursor(sqlite3.Cursor):
        def execute(self, sql, parameters=()):
            diagnostics["phase"] = "gold" if diagnostics.get("prediction_executed") else "prediction"
            return super().execute(sql, parameters)

        def fetchall(self):
            rows = super().fetchall()
            diagnostics[f"{diagnostics['phase']}_executed"] = True
            return rows

    class ObservedConnection(sqlite3.Connection):
        def cursor(self, *args, **kwargs):
            return super().cursor(factory=ObservedCursor)

    def authorize(action, arg1, arg2, database, trigger):
        allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ,
                   sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
        if action not in allowed or (action == sqlite3.SQLITE_FUNCTION and
                                    str(arg2).lower() in {"load_extension", "readfile", "writefile"}):
            diagnostics["authorization_denied"] = {"action": action, "arg1": arg1, "arg2": arg2}
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def interrupted():
        expired = time.monotonic() >= deadline
        if expired:
            diagnostics["deadline_exceeded"] = True
        return int(expired)

    path = Path(db_path).resolve(strict=True)
    conn = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, factory=ObservedConnection)
    conn.enable_load_extension(False)
    conn.execute("PRAGMA query_only=ON")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("PRAGMA cache_size=-2048")
    conn.set_authorizer(authorize)
    conn.set_progress_handler(interrupted, 1000)
    return conn


def _worker(pipe, official, utils, predicted, gold, path, index, timeout, memory_mb):
    diagnostics = {"prediction_executed": False, "gold_executed": False}
    try:
        limit = memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        deadline = time.monotonic() + timeout
        original_execute = utils.execute_sql

        def connect(dialect, requested):
            if dialect != "SQLite" or Path(requested).resolve() != Path(path).resolve():
                raise ValueError("Unexpected dialect or database path")
            return readonly_connection(requested, deadline, diagnostics)

        def observed_execute(*args):
            try:
                return original_execute(*args)
            except Exception as exc:
                diagnostics["execution_error"] = f"{type(exc).__name__}: {exc}"
                raise

        utils.connect_db = connect
        official.execute_sql = observed_execute
        result = official.execute_model(predicted, gold, path, index, timeout, "SQLite")
        if not diagnostics["gold_executed"] and not diagnostics.get("execution_error"):
            diagnostics["execution_error"] = "Official timeout before SQL pair completed"
        pipe.send({**result, **diagnostics})
    except Exception as exc:  # noqa: BLE001 - retain worker failures in the denominator
        pipe.send({"sql_idx": index, "res": 0, **diagnostics,
                   "execution_error": f"Worker {type(exc).__name__}: {exc}"})
    finally:
        pipe.close()


def evaluate_pair(official, utils, predicted, gold, path, index, timeout=30.0, memory_mb=256):
    # Linux CPU evaluation only: one fresh child at a time; no surviving SQL threads.
    context = mp.get_context("fork")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(sender, official, utils, predicted, gold,
                                                   str(path), index, timeout, memory_mb))
    started = time.monotonic()
    process.start()
    sender.close()
    result = None
    try:
        if receiver.poll(timeout + 5):
            try:
                result = receiver.recv()
            except EOFError:
                pass
    finally:
        process.join(timeout=0.1)
        if process.is_alive():
            process.terminate()
            process.join(timeout=1)
        if process.is_alive():
            process.kill()
            process.join()
        receiver.close()
    if result is None:
        result = {"sql_idx": index, "res": 0, "prediction_executed": False,
                  "gold_executed": False,
                  "execution_error": f"Worker timeout/crash (exitcode={process.exitcode})"}
    return {**result, "elapsed_seconds": round(time.monotonic() - started, 4)}


def summarize(official, results, aligned, difficulty_path):
    groups = {}
    for level in (*LEVELS, "overall"):
        rows = [r for r, a in zip(results, aligned, strict=True)
                if level == "overall" or a["difficulty"] == level]
        correct = sum(r["res"] for r in rows)
        groups[level] = {"count": len(rows), "correct": correct,
                         "ex_percent": 100 * correct / len(rows) if rows else None}
    # Use official difficulty aggregation whenever its nonempty-group assumption holds.
    if all(groups[level]["count"] for level in LEVELS):
        *scores, counts = official.compute_acc_by_diff(results, str(difficulty_path))
        for i, level in enumerate((*LEVELS, "overall")):
            assert counts[i] == groups[level]["count"]
            groups[level]["ex_percent"] = scores[i]
    return groups


def run_evaluation(root, mode, subset, output, predictions_path=None, inputs_path=None,
                   timeout=30.0, memory_mb=256):
    root, output = Path(root).resolve(), Path(output).resolve()
    if mode not in {"gold", "baseline"} or subset not in {"smoke", "pilot", "full"}:
        raise ValueError("Invalid evaluation mode/subset")
    if timeout <= 0 or not 64 <= memory_mb <= 512:
        raise ValueError("Require positive timeout and 64..512 MiB worker address-space limit")
    if mode == "baseline" and predictions_path is None:
        raise ValueError("Baseline evaluation requires real predictions")
    if mode == "gold" and (predictions_path is not None or inputs_path is not None):
        raise ValueError("Gold mode does not accept baseline input files")
    source_path = root / "data/bird/raw/mini_dev_questions.json"
    reference_path = root / "data/bird/prepared/mini_dev.jsonl"
    pilot_path = root / "data/bird/prepared/pilot_50.jsonl"
    raw, reference, pilot = map(load_records, (source_path, reference_path, pilot_path))
    validate_reference(raw, reference)
    if len(pilot) != 50:
        raise ValueError("Expected 50 pilot samples")
    align_samples(reference, pilot)
    selected = reference if subset == "full" else pilot[:2] if subset == "smoke" else pilot
    expected = {"smoke": 2, "pilot": 50, "full": 500}[subset]
    predictions = None
    provenance_paths = [source_path, reference_path, pilot_path, Path(__file__).resolve(),
                        root / "scripts/bird_evaluation.lock.json",
                        root / "scripts/evaluate_bird.py", root / "requirements-evaluation.txt"]
    if mode == "baseline":
        predictions_path = Path(predictions_path).resolve()
        if inputs_path is None:
            suffix = "_predictions.jsonl"
            if not predictions_path.name.endswith(suffix):
                raise ValueError("Use baseline *_predictions.jsonl or supply --inputs")
            inputs_path = predictions_path.with_name(
                predictions_path.name[:-len(suffix)] + "_inputs.jsonl")
        inputs_path = Path(inputs_path).resolve()
        selected = load_records(inputs_path)
        if subset != "smoke" and {r["sample_id"] for r in selected} != {
                r["sample_id"] for r in (reference if subset == "full" else pilot)}:
            raise ValueError(f"Saved inputs do not match the {subset} sample set")
        predictions = load_records(predictions_path)
        provenance_paths.extend([predictions_path, inputs_path])
    if len(selected) != expected:
        raise ValueError(f"Expected {expected} selected samples, got {len(selected)}")
    aligned = align_samples(reference, selected, predictions)
    databases = find_databases(root / "data/bird/raw/mini_dev_complete")
    if len(databases) != 11 or set(databases) != {r["db_id"] for r in reference}:
        raise ValueError("Expected exactly the 11 Mini-Dev SQLite databases")
    for row in reference:
        if (root / row["database_path"]).resolve() != databases[row["db_id"]]:
            raise ValueError(f"Database path mismatch: {row['sample_id']}")
    parents = {p.parent.parent for p in databases.values()}
    if len(parents) != 1 or any(p != p.parent.parent / k / f"{k}.sqlite"
                               for k, p in databases.items()):
        raise ValueError("Database layout must be <root>/<db_id>/<db_id>.sqlite")
    db_root = str(parents.pop()) + os.sep
    official, utils, lock = load_official(root)
    # Reserve an entirely new run directory before writing any artifacts.
    output.mkdir(parents=True, exist_ok=False)
    with (output / "evaluation.log").open("x", encoding="utf-8", buffering=1) as log:
        def emit(message):
            print(message, flush=True)
            print(message, file=log)

        emit(f"mode={mode} subset={subset} count={len(aligned)} workers=1 timeout={timeout}s")
        emit(f"Official commit: {lock['commit']}; SQLite read-only + authorizer enabled")
        before = {str(p): sha256(p) for p in [*provenance_paths, *databases.values()]}
        manifest = {"mode": mode, "subset": subset, "sample_count": len(aligned),
                    "started_at_utc": datetime.now(timezone.utc).isoformat(),
                    "official": lock, "source_sha256": before, "db_root": db_root,
                    "num_cpus": 1, "timeout_seconds": timeout, "worker_memory_mb": memory_mb,
                    "python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
                    "packages": {p: importlib.metadata.version(p) for p in
                                 ("func-timeout", "psycopg2-binary", "PyMySQL")},
                    "safety": "mode=ro, query_only, SELECT authorizer, per-pair child process",
                    "argv": sys.argv}
        write_json(output / "manifest.json", manifest)
        write_json(output / "predictions.json", {
            str(a["sql_idx"]): a["predicted_sql"] + SEPARATOR + a["db_id"] for a in aligned})
        with (output / "gold.sql").open("x", encoding="utf-8") as handle:
            for a in aligned:
                handle.write(a["gold_sql"] + "\t" + a["db_id"] + "\n")
        for name, rows in (("difficulty.jsonl", [{"difficulty": a["difficulty"]} for a in aligned]),
                           ("mapping.jsonl", aligned)):
            with (output / name).open("x", encoding="utf-8") as handle:
                for row in rows:
                    write_jsonl_record(handle, row)
        predicted, _ = utils.package_sqls(str(output / "predictions.json"), db_root, mode="pred")
        gold, paths = utils.package_sqls(str(output / "gold.sql"), db_root, mode="gt")
        if not len(predicted) == len(gold) == len(paths) == len(aligned):
            raise ValueError("Official parser length mismatch")
        for i, a in enumerate(aligned):
            if predicted[i] != a["predicted_sql"] or gold[i] != a["gold_sql"] \
                    or Path(paths[i]) != databases[a["db_id"]]:
                raise ValueError(f"Official parser round-trip mismatch at {i}")
        results = []
        with (output / "per_sample.jsonl").open("x", encoding="utf-8") as handle, \
                (output / "failures.jsonl").open("x", encoding="utf-8") as failures:
            for i, a in enumerate(aligned):
                result = evaluate_pair(official, utils, predicted[i], gold[i], paths[i],
                                       i, timeout, memory_mb)
                if not result["res"] and not result.get("execution_error"):
                    result["execution_error"] = "Result sets differ (official EX)"
                record = {**a, **result}
                results.append(result)
                write_jsonl_record(handle, record)
                if not result["res"]:
                    write_jsonl_record(failures, record)
                emit(f"[{i + 1}/{len(aligned)}] {a['sample_id']} EX={result['res']} "
                     f"{result['elapsed_seconds']}s {result.get('execution_error', '')}")
        after = {str(p): sha256(p) for p in [*provenance_paths, *databases.values()]}
        unchanged = before == after
        summary = {"mode": mode, "subset": subset, "official_commit": lock["commit"],
                   "sample_count": len(results), "metrics": summarize(
                       official, results, aligned, output / "difficulty.jsonl"),
                   "prediction_executed": sum(r["prediction_executed"] for r in results),
                   "gold_executed": sum(r["gold_executed"] for r in results),
                   "failed_count": sum(not r["res"] for r in results),
                   "generation_status_counts": dict(Counter(a["generation_status"] for a in aligned)),
                   "sources_and_databases_unchanged": unchanged,
                   "finished_at_utc": datetime.now(timezone.utc).isoformat()}
        write_json(output / "integrity.json", {"unchanged": unchanged, "sha256_after": after})
        write_json(output / "summary.json", summary)
        scores = [summary["metrics"][level]["ex_percent"] for level in (*LEVELS, "overall")]
        counts = [summary["metrics"][level]["count"] for level in (*LEVELS, "overall")]
        utils.print_data([s if s is not None else float("nan") for s in scores], counts,
                         metric="EX", result_log_file=str(output / "official_ex.txt"))
        emit(json.dumps(summary, ensure_ascii=False))
        if not unchanged:
            raise RuntimeError("Source/database integrity changed during evaluation; investigate")
        return summary
