import json
import sqlite3

from agentic_bi.bird import deterministic_subset, find_databases, load_records, schema_for_database


def test_data_helpers(tmp_path):
    db_dir = tmp_path / "db"
    db_dir.mkdir()
    database = db_dir / "toy.sqlite"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE people (id INTEGER PRIMARY KEY, name TEXT NOT NULL)")
    records_path = tmp_path / "records.json"
    records_path.write_text(json.dumps([{"question_id": 1}, {"question_id": 2}]))

    assert len(load_records(records_path)) == 2
    assert find_databases(tmp_path)["toy"] == database.resolve()
    assert schema_for_database(database)["people"][0]["name"] == "id"
    assert len(deterministic_subset(load_records(records_path), 1, "seed")) == 1

