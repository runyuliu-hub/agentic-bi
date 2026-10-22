#!/usr/bin/env python3
"""Re-run only failures with a separate timeout; never change the original EX report."""
import argparse
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from agentic_bi.baseline import write_jsonl_record
from agentic_bi.bird import load_records
from agentic_bi.evaluation import evaluate_pair, load_official, sha256, write_json


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Completed evaluation directory")
    parser.add_argument("--timeout", type=float, default=30.0,
                        help="Seconds for the entire Prediction/Gold pair (default: 30; max: 1000)")
    parser.add_argument("--sample-id", action="append",
                        help="Retry only this failed sample; repeat to select multiple IDs")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not 0 < args.timeout <= 1000:
        parser.error("Diagnostic timeout must be within (0, 1000] seconds")
    return args


def select_failures(failures, sample_ids):
    if sample_ids is None:
        return failures
    requested = set(sample_ids)
    if len(requested) != len(sample_ids):
        raise ValueError("Duplicate --sample-id values")
    unknown = requested - {row["sample_id"] for row in failures}
    if unknown:
        raise ValueError(f"Sample IDs are not failures in the original run: {sorted(unknown)}")
    return [row for row in failures if row["sample_id"] in requested]


def main():
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    run = args.run.resolve()
    previous = json.loads((run / "summary.json").read_text())
    manifest = json.loads((run / "manifest.json").read_text())
    if not previous["sources_and_databases_unchanged"]:
        raise ValueError("Original run failed integrity checks")
    failures = load_records(run / "failures.jsonl")
    if not failures or len(failures) != previous["failed_count"]:
        raise ValueError("No failures or inconsistent failure count")
    failures = select_failures(failures, args.sample_id)
    official, utils, lock = load_official(root)
    if lock != manifest["official"]:
        raise ValueError("Official source differs from the original run")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or root / "results/evaluation" / f"diagnostic_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    paths = {row["db_id"]: Path(manifest["db_root"]) / row["db_id"] / f"{row['db_id']}.sqlite"
             for row in failures}
    before = {str(p): sha256(p) for p in paths.values()}
    if any(digest != manifest["source_sha256"][name] for name, digest in before.items()):
        raise ValueError("Database differs from original run")
    write_json(output / "manifest.json", {
        "purpose": "Failure-only diagnostic; not a replacement full-dataset EX result",
        "original_run": str(run), "timeout_seconds": args.timeout,
        "selected_sample_ids": [row["sample_id"] for row in failures],
        "worker_memory_mb": manifest["worker_memory_mb"], "num_cpus": 1, "official": lock,
        "sha256_before": before,
        "code_sha256": {str(p): sha256(p) for p in
                        (Path(__file__), root / "src/agentic_bi/evaluation.py")},
        "failures_sha256": sha256(run / "failures.jsonl")})
    results = []
    with (output / "diagnostics.jsonl").open("x", encoding="utf-8") as handle, \
            (output / "evaluation.log").open("x", encoding="utf-8", buffering=1) as log:
        for row in failures:
            path = paths[row["db_id"]]
            with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as conn:
                plan = conn.execute("EXPLAIN QUERY PLAN " + row["gold_sql"]).fetchall()
            print(f"Diagnosing {row['sample_id']} with {args.timeout}s", flush=True)
            result = evaluate_pair(official, utils, row["predicted_sql"], row["gold_sql"],
                                   path, row["sql_idx"], args.timeout, manifest["worker_memory_mb"])
            record = {"original": row, "query_plan": plan, "diagnostic_result": result}
            results.append(record)
            write_jsonl_record(handle, record)
            print(json.dumps(record), file=log)
            print(json.dumps(result), flush=True)
    after = {str(p): sha256(p) for p in paths.values()}
    write_json(output / "integrity.json", {"unchanged": before == after, "sha256_after": after})
    write_json(output / "summary.json", {
        "purpose": "Failure-only diagnostic; original full EX unchanged",
        "diagnosed": len(results), "passed": sum(r["diagnostic_result"]["res"] for r in results),
        "timeout_seconds": args.timeout, "databases_unchanged": before == after})
    if before != after:
        raise RuntimeError("Database changed during diagnostic")
    print(f"Diagnostic artifacts: {output.resolve()}")


if __name__ == "__main__":
    main()
