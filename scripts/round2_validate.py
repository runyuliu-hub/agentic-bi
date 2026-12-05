#!/usr/bin/env python3
"""Score held-out training-database predictions using the locked pair evaluator."""
import json
import sys
from pathlib import Path

from agentic_bi.evaluation import evaluate_pair, load_official

root = Path(__file__).resolve().parents[1]
official, utils, _ = load_official(root)
with Path(sys.argv[1]).open(encoding="utf-8") as source:
    rows = [json.loads(line) for line in source]
if not rows:
    raise ValueError("Validation requires at least one row")
db_root = (root / "data/bird/raw/round2_training/train/train_databases").resolve()
scores = []
for i, row in enumerate(rows):
    db = Path(row["database_path"]).resolve(strict=True)
    if not db.is_relative_to(db_root):
        raise ValueError("Validation database must be in the BIRD training split directory")
    result = (evaluate_pair(official, utils, row["prediction"], row["target_sql"], db, i)
              if row["prediction"] is not None else {"res": 0, "phase": "parse"})
    scores.append({"sample_id": row["sample_id"], **result})
print(json.dumps({"count": len(scores), "correct": sum(row["res"] for row in scores), "rows": scores}))
