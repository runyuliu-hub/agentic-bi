"""Mapping and safety regressions; toy SQL here is test data, never model output."""
import json
import sqlite3
from pathlib import Path

import pytest

from agentic_bi.evaluation import (
    FAILED_SQL,
    align_samples,
    evaluate_pair,
    load_official,
    readonly_connection,
    sha256,
    summarize,
    validate_reference,
    write_json,
)


def reference():
    return [{"sample_id": f"mini_dev_{i}", "question_id": i, "db_id": "toy",
             "SQL": f"SELECT {i}", "target_sql": f"SELECT {i}", "difficulty": "moderate"}
            for i in range(3)]


def prediction(row, index, position):
    return {"sample_id": row["sample_id"], "question_id": row["question_id"],
            "db_id": row["db_id"], "mini_dev_index": index, "sample_index": position,
            "generation_status": "generated", "predicted_sql": row["SQL"], "is_mock": False}


def test_subset_and_prediction_order_are_independent():
    rows = reference()
    selected = [rows[2], rows[0]]
    predictions = [prediction(rows[0], 0, 1), prediction(rows[2], 2, 0)]
    aligned = align_samples(rows, selected, predictions)
    assert [r["mini_dev_index"] for r in aligned] == [2, 0]
    assert [r["gold_sql"] for r in aligned] == ["SELECT 2", "SELECT 0"]
    assert [r["predicted_sql"] for r in aligned] == ["SELECT 2", "SELECT 0"]


@pytest.mark.parametrize("field,value", [("db_id", "wrong"), ("mini_dev_index", 1),
                                        ("question_id", 999), ("sample_index", 9)])
def test_prediction_mapping_mismatch(field, value):
    rows = reference()
    pred = {**prediction(rows[0], 0, 0), field: value}
    with pytest.raises(ValueError, match=field):
        align_samples(rows, rows[:1], [pred])


def test_missing_failed_and_empty_predictions_keep_denominator():
    rows = reference()
    failed = {**prediction(rows[1], 1, 1), "generation_status": "generation_error",
              "predicted_sql": None, "error_message": "GPU failure"}
    empty = {**prediction(rows[2], 2, 2), "predicted_sql": ""}
    aligned = align_samples(rows, rows, [failed, empty])
    assert len(aligned) == 3
    assert all(r["predicted_sql"] == FAILED_SQL for r in aligned)
    assert aligned[0]["generation_status"] == "missing_prediction"
    assert aligned[1]["generation_error"] == "GPU failure"


def test_duplicate_unknown_and_mock_rejected():
    rows = reference()
    pred = prediction(rows[0], 0, 0)
    for predictions in ([pred, pred], [{**pred, "sample_id": "unknown"}],
                        [{**pred, "is_mock": True}]):
        with pytest.raises(ValueError):
            align_samples(rows, rows[:1], predictions)
    with pytest.raises(ValueError):
        align_samples(rows, [rows[0], rows[0]])


def test_reference_requires_original_500_and_exact_gold():
    rows = [{"question_id": i, "db_id": "toy", "difficulty": "simple", "SQL": "SELECT 1"}
            for i in range(500)]
    prepared = [{**r, "sample_id": f"mini_dev_{i}", "target_sql": r["SQL"]}
                for i, r in enumerate(rows)]
    validate_reference(rows, prepared)
    with pytest.raises(ValueError, match="500-row"):
        validate_reference(rows[:2], prepared[:2])
    prepared[42]["target_sql"] = "SELECT 2"
    with pytest.raises(ValueError, match="Gold SQL mismatch"):
        validate_reference(rows, prepared)


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "toy.sqlite"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE items (id INTEGER)")
        conn.execute("INSERT INTO items VALUES (1)")
    return path


@pytest.mark.parametrize("sql", ["DELETE FROM items", "DROP TABLE items",
                                "UPDATE items SET id=2", "CREATE TABLE bad (x)",
                                "ATTACH DATABASE ':memory:' AS other",
                                "PRAGMA query_only=OFF", "VACUUM",
                                "SELECT load_extension('missing')",
                                "WITH t AS (SELECT 1) DELETE FROM items"])
def test_sqlite_authorizer_blocks_mutations(database, sql):
    import time
    before = sha256(database)
    conn = readonly_connection(database, time.monotonic() + 10, {})
    try:
        assert conn.execute("SELECT * FROM items").fetchall() == [(1,)]
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute(sql)
    finally:
        conn.close()
    assert sha256(database) == before


@pytest.fixture
def official():
    pytest.importorskip("func_timeout", reason="Install requirements-evaluation.txt")
    pytest.importorskip("psycopg2")
    pytest.importorskip("pymysql")
    root = Path(__file__).resolve().parents[1]
    lock = json.loads((root / "scripts/bird_evaluation.lock.json").read_text())
    if not (root / "data/bird/evaluator" / lock["commit"]).exists():
        pytest.skip("Run scripts/setup_bird_evaluation.py for official integration tests")
    scorer, utils, _ = load_official(root)
    return scorer, utils


def test_official_execution_and_failure_diagnostics(official, database):
    scorer, utils = official
    before = sha256(database)
    for sql, score, error in [("SELECT * FROM items", 1, None),
                              ("SELECT 2", 0, None),
                              ("SELECT missing FROM items", 0, "no such column"),
                              ("DELETE FROM items", 0, "not authorized")]:
        result = evaluate_pair(scorer, utils, sql, "SELECT * FROM items", database, 0)
        assert result["res"] == score
        if error:
            assert error in result["execution_error"]
        else:
            assert result["prediction_executed"] and result["gold_executed"]
    # Missing predictions must score zero even when the gold result is empty.
    result = evaluate_pair(scorer, utils, FAILED_SQL,
                           "SELECT * FROM items WHERE 0", database, 0)
    assert result["res"] == 0
    assert sha256(database) == before


def test_official_timeout_kills_query(official, database):
    import multiprocessing
    import time
    scorer, utils = official
    sql = "WITH RECURSIVE t(x) AS (VALUES(1) UNION ALL SELECT x+1 FROM t) SELECT sum(x) FROM t"
    started = time.monotonic()
    result = evaluate_pair(scorer, utils, sql, "SELECT 1", database, 0, timeout=0.1)
    assert result["res"] == 0 and result["execution_error"]
    assert time.monotonic() - started < 7
    assert not multiprocessing.active_children()


def test_empty_difficulty_groups_and_no_overwrite(official, tmp_path):
    scorer, _ = official
    aligned = align_samples(reference(), reference()[:2])
    result = summarize(scorer, [{"res": 1}, {"res": 0}], aligned, None)
    assert result["overall"]["ex_percent"] == 50
    assert result["simple"]["ex_percent"] is None
    path = tmp_path / "summary.json"
    write_json(path, result)
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        write_json(path, {})
    assert path.read_bytes() == before
