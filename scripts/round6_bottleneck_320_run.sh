#!/bin/bash
set -eu -o pipefail
cd /home/ubuntu/agentic-bi
export PYTHONPATH="$PWD/src" HF_HUB_CACHE=/srv/agentic-bi-hf/hub HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
out=results/round6_bottleneck_320
export TMPDIR="$(realpath "$out")/tmp"
mkdir -p "$TMPDIR"
export MPLCONFIGDIR="$TMPDIR/matplotlib" TRITON_CACHE_DIR="$TMPDIR/triton"
echo "Waiting for completed Last Layer official evaluation and comparison"
while [[ ! -s results/round5_last_layer/comparison.md ]]; do sleep 30; done
.venv/bin/python -c 'import json; from pathlib import Path; p=Path("results/round5_last_layer/minidev/evaluation/summary.json"); assert json.loads(p.read_text())["sample_count"] == 500'
while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; do sleep 30; done
echo "Starting width-320 training"
.venv-gpu/bin/python scripts/round6_bottleneck_320_train.py --epochs 2 --complete-epochs --hours 72 --output "$out" "$@"
mkdir -p "$out/minidev"
cp -n results/round2/a2_minidev/inputs.jsonl "$out/minidev/"
.venv-gpu/bin/python scripts/round6_bottleneck_320_eval.py generate --output "$out/minidev" --adapter "$out/final_adapter"
.venv/bin/python scripts/evaluate_bird.py baseline --subset full --inputs "$out/minidev/inputs.jsonl" --predictions "$out/minidev/predictions.jsonl" --output "$out/minidev/evaluation"

.venv/bin/python scripts/round6_bottleneck_320_compare.py
