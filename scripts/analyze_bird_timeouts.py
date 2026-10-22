#!/usr/bin/env python3
"""Collect read-only plan evidence and bounded scalar probes for two BIRD Gold timeouts.

This is query-plan analysis, not an EX run. It never rewrites or scores a Gold query.
"""
import argparse
import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

from agentic_bi.bird import load_records
from agentic_bi.evaluation import readonly_connection, sha256, write_json

PROBES = {
    "mini_dev_701": {
        "users_count": "SELECT COUNT(*) FROM users",
        "posts_count": "SELECT COUNT(*) FROM posts",
        "outer_join_rows": "SELECT COUNT(*) FROM posts p JOIN users u ON u.Id=p.OwnerUserId",
        "aggregate_once": "SELECT MAX(Reputation) FROM users",
    },
    "mini_dev_518": {
        "legalities_count": "SELECT COUNT(*) FROM legalities",
        "banned_count": "SELECT COUNT(*) FROM legalities WHERE status='Banned'",
        "outer_join_rows": "SELECT COUNT(*) FROM legalities l JOIN cards c ON c.uuid=l.uuid "
                           "WHERE l.status='Banned'",
        "aggregate_once": "SELECT format, COUNT(*) FROM legalities WHERE status='Banned' "
                          "GROUP BY format ORDER BY COUNT(*) DESC LIMIT 1",
    },
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((args.run / "manifest.json").read_text())
    failures = {r["sample_id"]: r for r in load_records(args.run / "failures.jsonl")}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = root / "results/evaluation" / f"timeout_plan_analysis_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    records, before, after = [], {}, {}
    for sample_id, probes in PROBES.items():
        original = failures[sample_id]
        db_id = original["db_id"]
        path = Path(manifest["db_root"]) / db_id / f"{db_id}.sqlite"
        before[str(path)] = sha256(path)
        if before[str(path)] != manifest["source_sha256"][str(path)]:
            raise ValueError("Database differs from the original Gold run")
        # PRAGMA below only reads fixed table names on a mode=ro connection.
        tables = ("users", "posts") if sample_id == "mini_dev_701" else ("legalities", "cards")
        with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as conn:
            plans = conn.execute("EXPLAIN QUERY PLAN " + original["gold_sql"]).fetchall()
            bytecode = conn.execute("EXPLAIN " + original["gold_sql"]).fetchall()
            indexes = {table: conn.execute(f"PRAGMA index_list({table})").fetchall()
                       for table in tables}
            index_columns = {index[1]: conn.execute(
                'PRAGMA index_info("' + index[1].replace('"', '""') + '")').fetchall()
                for listed in indexes.values() for index in listed}
        measured = {}
        for name, sql in probes.items():
            diagnostics = {}
            started = time.monotonic()
            conn = readonly_connection(path, started + 5, diagnostics)
            try:
                rows = conn.execute(sql).fetchall()
                measured[name] = {"sql": sql, "rows": rows,
                                  "elapsed_seconds": time.monotonic() - started}
            except sqlite3.Error as exc:
                measured[name] = {"sql": sql, "error": str(exc), **diagnostics}
            finally:
                conn.close()
        record = {"sample_id": sample_id, "database_id": db_id,
                  "gold_sql": original["gold_sql"], "query_plan": plans,
                  "bytecode_columns": ["addr", "opcode", "p1", "p2", "p3", "p4", "p5", "comment"],
                  "bytecode": bytecode, "indexes": indexes, "index_columns": index_columns,
                  "scalar_probes": measured}
        records.append(record)
        print(sample_id, json.dumps(measured), flush=True)
        after[str(path)] = sha256(path)
    write_json(output / "analysis.json", {
        "purpose": "Read-only query-plan investigation, not an EX result",
        "sqlite_version": sqlite3.sqlite_version, "original_run": str(args.run.resolve()),
        "probe_timeout_seconds": 5, "code_sha256": sha256(Path(__file__)),
        "sha256_before": before, "sha256_after": after,
        "databases_unchanged": before == after, "records": records})
    if before != after:
        raise RuntimeError("Database changed during read-only analysis")
    print(f"Analysis artifacts: {output}")


if __name__ == "__main__":
    main()
