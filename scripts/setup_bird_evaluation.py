#!/usr/bin/env python3
"""Fetch only audited upstream files at an immutable commit; never overwrite files."""
import hashlib
import json
import urllib.request
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    lock = json.loads((root / "scripts/bird_evaluation.lock.json").read_text())
    destination = root / "data/bird/evaluator" / lock["commit"]
    for name, expected in lock["sha256"].items():
        path = destination / name
        if path.exists():
            data = path.read_bytes()
        else:
            url = f"https://raw.githubusercontent.com/bird-bench/mini_dev/{lock['commit']}/{name}"
            with urllib.request.urlopen(url, timeout=30) as response:
                data = response.read(1_000_001)
            if len(data) > 1_000_000:
                raise ValueError(f"Unexpected upstream file size: {name}")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch; refusing to use or overwrite {path}")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as handle:
                handle.write(data)
        print(f"Verified {name}")
    print(f"Official source ready: {destination}")
    print("Install CPU-only dependencies: .venv/bin/python -m pip install -r requirements-evaluation.txt")


if __name__ == "__main__":
    main()
