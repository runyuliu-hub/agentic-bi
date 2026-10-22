#!/usr/bin/env python3
"""CPU-only official BIRD EX: gold self-check or existing real baseline predictions."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

from agentic_bi.evaluation import run_evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("gold", "baseline"))
    parser.add_argument("--subset", choices=("smoke", "pilot", "full"), default="full")
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--inputs", type=Path, help="Defaults to sibling *_inputs.jsonl")
    parser.add_argument("--output", type=Path, help="Must not exist; default is a new timestamped folder")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--memory-mb", type=int, default=256, help="Per-worker address-space cap")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or root / "results/evaluation" / f"{args.mode}_{args.subset}_{stamp}"
    summary = run_evaluation(root, args.mode, args.subset, output, args.predictions,
                             args.inputs, args.timeout, args.memory_mb)
    print(f"Artifacts: {output.resolve()}")
    if args.mode == "gold" and summary["failed_count"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
