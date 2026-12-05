#!/usr/bin/env bash
set -euo pipefail
out=$1
ckpt=$2
.venv-gpu/bin/python -u scripts/round7_grpo.py --output "$out/train" --resume-adapter "$ckpt"
mkdir "$out/mini_dev"
cp results/round2/a2_minidev/inputs.jsonl "$out/mini_dev/inputs.jsonl"
.venv-gpu/bin/python -u scripts/round2_minidev.py generate --output "$out/mini_dev" --adapter "$out/train/final_adapter"
.venv/bin/python -u scripts/evaluate_bird.py baseline --subset full --predictions "$out/mini_dev/predictions.jsonl" --inputs "$out/mini_dev/inputs.jsonl" --output "$out/mini_dev/evaluation"
