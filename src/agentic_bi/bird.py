from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any


def load_records(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if text.startswith("["):
        records = json.loads(text)
    else:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(records, list):
        raise TypeError(f"Expected a list or JSONL records in {path}")
    return records


def find_databases(root: Path) -> dict[str, Path]:
    databases: dict[str, Path] = {}
    for path in root.rglob("*.sqlite"):
        # The official ZIP contains macOS AppleDouble metadata under __MACOSX.
        if "__MACOSX" in path.parts or path.name.startswith("._"):
            continue
        db_id = path.stem
        if db_id in databases and databases[db_id] != path:
            raise ValueError(f"Duplicate database id {db_id}: {databases[db_id]} and {path}")
        databases[db_id] = path.resolve()
    return databases


def schema_for_database(path: Path) -> dict[str, list[dict[str, Any]]]:
    uri = f"file:{path.resolve()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        tables = [
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        return {
            table: [
                {"name": row[1], "type": row[2], "not_null": bool(row[3]), "primary_key": bool(row[5])}
                for row in connection.execute(f'PRAGMA table_info("{table.replace(chr(34), chr(34) * 2)}")')
            ]
            for table in tables
        }


def foreign_keys_for_database(path: Path) -> dict[str, list[dict[str, str]]]:
    """Return table-level foreign-key relationships from a SQLite database."""
    uri = f"file:{path.resolve()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        tables = [
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        foreign_keys: dict[str, list[dict[str, str]]] = {}
        for table in tables:
            escaped = table.replace(chr(34), chr(34) * 2)
            foreign_keys[table] = [
                {
                    "from_column": str(row[3]),
                    "to_table": str(row[2]),
                    "to_column": str(row[4]),
                }
                for row in connection.execute(f'PRAGMA foreign_key_list("{escaped}")')
            ]
        return foreign_keys


def row_counts_for_database(path: Path) -> dict[str, int]:
    """Count rows in each user table without opening the database for writes."""
    uri = f"file:{path.resolve()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        tables = [
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        counts: dict[str, int] = {}
        for table in tables:
            escaped = table.replace(chr(34), chr(34) * 2)
            counts[table] = int(connection.execute(f'SELECT COUNT(*) FROM "{escaped}"').fetchone()[0])
        return counts


def schema_to_text(schema: dict[str, list[dict[str, Any]]]) -> str:
    """Create a compact, deterministic text representation for model prompts."""
    rendered_tables = []
    for table, columns in sorted(schema.items()):
        rendered_columns = []
        for column in columns:
            label = f"{column['name']} {column['type'] or 'UNKNOWN'}"
            if column.get("primary_key"):
                label += " PRIMARY KEY"
            rendered_columns.append(label)
        rendered_tables.append(f"{table}({', '.join(rendered_columns)})")
    return "; ".join(rendered_tables)


def deterministic_subset(records: list[dict[str, Any]], size: int, seed: str) -> list[dict[str, Any]]:
    def rank(record: dict[str, Any]) -> str:
        identity = str(record.get("question_id", record.get("question", "")))
        return hashlib.sha256(f"{seed}:{identity}".encode()).hexdigest()

    return sorted(records, key=rank)[:size]

