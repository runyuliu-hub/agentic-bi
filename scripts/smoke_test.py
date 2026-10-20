#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    prepared = Path("data/bird/prepared/mini_dev.jsonl")
    rows = [json.loads(line) for line in prepared.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 500
    assert len({row["db_id"] for row in rows}) == 11
    sample = rows[0]
    with sqlite3.connect(f"file:{Path(sample['database_path']).resolve()}?mode=ro", uri=True) as connection:
        connection.execute("SELECT 1").fetchone()
    if args.gpu:
        subprocess.run(["nvidia-smi"], check=True, stdout=subprocess.DEVNULL)
        import torch

        assert torch.cuda.is_available()
        import bitsandbytes  # noqa: F401
        import peft  # noqa: F401
        import transformers  # noqa: F401
        print(f"GPU ready: {torch.cuda.get_device_name(0)}")
    print("PASS: 500 Mini-Dev records, 11 databases, SQLite read-only access")


if __name__ == "__main__":
    main()

