#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from agentic_bi.bird import (
    deterministic_subset,
    find_databases,
    foreign_keys_for_database,
    load_records,
    row_counts_for_database,
    schema_for_database,
    schema_to_text,
)


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("data/bird/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/bird/prepared"))
    parser.add_argument("--pilot-size", type=int, default=50)
    args = parser.parse_args()

    questions = args.raw / "mini_dev_questions.json"
    if not questions.exists():
        raise SystemExit("Mini-Dev is missing. Run: python scripts/download_bird.py --mini-dev")
    records = load_records(questions)
    if len(records) != 500:
        raise ValueError(f"Expected 500 Mini-Dev records, found {len(records)}")
    databases = find_databases(args.raw / "mini_dev_complete")
    missing = sorted({row["db_id"] for row in records} - databases.keys())
    if missing:
        raise ValueError(f"Missing SQLite databases for: {', '.join(missing)}")

    schema_cache = {db_id: schema_for_database(path) for db_id, path in databases.items()}
    schema_text_cache = {db_id: schema_to_text(schema) for db_id, schema in schema_cache.items()}
    database_profiles = {
        db_id: {
            "database_path": str(path.relative_to(Path.cwd().resolve())),
            "schema": schema_cache[db_id],
            "schema_text": schema_text_cache[db_id],
            "foreign_keys": foreign_keys_for_database(path),
            "row_counts": row_counts_for_database(path),
        }
        for db_id, path in databases.items()
    }
    prepared = []
    for index, row in enumerate(records):
        item = dict(row)
        item["sample_id"] = f"mini_dev_{row.get('question_id', index)}"
        item["split"] = "mini_dev"
        item["database_path"] = str(databases[row["db_id"]].relative_to(Path.cwd().resolve()))
        item["schema"] = schema_cache[row["db_id"]]
        item["schema_text"] = schema_text_cache[row["db_id"]]
        item["target_sql"] = item["SQL"]
        prepared.append(item)

    args.output.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output / "mini_dev.jsonl", prepared)
    write_jsonl(args.output / "pilot_50.jsonl", deterministic_subset(prepared, args.pilot_size, "agentic-bi-v1"))
    (args.output / "database_schemas.json").write_text(
        json.dumps(database_profiles, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    train_path = args.raw / "train_metadata/data/train-00000-of-00001.jsonl"
    train_records = load_records(train_path) if train_path.exists() else []
    if train_records:
        prepared_train_metadata = []
        for index, row in enumerate(train_records):
            item = dict(row)
            item["sample_id"] = f"train_{index}"
            item["split"] = "train_metadata"
            item["target_sql"] = item["SQL"]
            prepared_train_metadata.append(item)
        write_jsonl(args.output / "train_metadata.jsonl", prepared_train_metadata)
    train_database_root = args.raw / "train_databases"
    train_databases = find_databases(train_database_root) if train_database_root.exists() else {}
    if train_records and train_databases:
        missing_train = sorted({row["db_id"] for row in train_records} - train_databases.keys())
        if missing_train:
            raise ValueError(f"Missing training databases for: {', '.join(missing_train)}")
        train_schema_cache = {
            db_id: schema_for_database(path) for db_id, path in train_databases.items()
        }
        prepared_train = []
        for row in train_records:
            item = dict(row)
            database = train_databases[row["db_id"]]
            item["database_path"] = str(database.relative_to(Path.cwd().resolve()))
            item["schema"] = train_schema_cache[row["db_id"]]
            prepared_train.append(item)
        write_jsonl(args.output / "train.jsonl", prepared_train)
    source_hash = hashlib.sha256(questions.read_bytes()).hexdigest()
    manifest = {
        "source_sha256": source_hash,
        "records": len(prepared),
        "pilot_records": args.pilot_size,
        "train_metadata_records": len(train_records),
        "prepared_train_records": len(train_records) if train_databases else 0,
        "train_database_count": len(train_databases),
        "database_count": len({row["db_id"] for row in records}),
        "database_profile_count": len(database_profiles),
        "duplicate_mini_dev_questions": len(records)
        - len({str(row.get("question", "")).strip().casefold() for row in records}),
        "duplicate_train_questions": len(train_records)
        - len({str(row.get("question", "")).strip().casefold() for row in train_records}),
        "difficulty": dict(sorted(Counter(row.get("difficulty", "unknown") for row in records).items())),
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

