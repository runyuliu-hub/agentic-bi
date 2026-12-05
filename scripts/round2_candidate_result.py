#!/usr/bin/env python3
"""Compute a bounded result signature from one read-only candidate query."""
import json
import resource
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path

from agentic_bi.baseline import digest, extract_sql
from agentic_bi.evaluation import readonly_connection


def result_signature(db, sql):
    connection = readonly_connection(db, time.monotonic() + 10, {})
    rows, result_bytes = set(), 0
    with closing(connection):
        cursor = connection.cursor().execute(extract_sql(sql))
        for index, row in enumerate(cursor, start=1):
            if index > 5000:
                return {"state": "incomplete"}
            values = [
                ["blob", value.hex()] if isinstance(value, bytes) else
                int(value) if isinstance(value, float) and value.is_integer() else value
                for value in row
            ]
            encoded = json.dumps(values, ensure_ascii=False, separators=(",", ":"))
            result_bytes += len(encoded.encode("utf-8"))
            if result_bytes > 4 * 1024 * 1024:
                return {"state": "incomplete"}
            rows.add(encoded)
    return {"state": "complete", "signature": digest(sorted(rows)), "empty": not rows}


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_AS, (256 * 2**20, 256 * 2**20))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    db = Path(sys.argv[1]).resolve(strict=True)
    allowed = Path(sys.argv[2]).resolve(strict=True)
    if not db.is_relative_to(allowed):
        raise ValueError("Candidate database is outside the configured split")
    try:
        result = result_signature(db, json.load(sys.stdin)["sql"])
    except (ValueError, sqlite3.Error, MemoryError) as exc:
        result = {"state": "error", "error": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(result))
