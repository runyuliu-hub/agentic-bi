#!/bin/bash
set -eu -o pipefail
cd /home/ubuntu/agentic-bi
export PYTHONPATH="$PWD/src" HF_HUB_CACHE=/srv/agentic-bi-hf/hub HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
out=results/round3_prefix_tuning_warmstart
export TMPDIR="$(realpath "$out")/tmp"
mkdir -p "$TMPDIR"
export MPLCONFIGDIR="$TMPDIR/matplotlib" TRITON_CACHE_DIR="$TMPDIR/triton"
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; then
    echo "GPU occupied"
    exit 1
fi
.venv-gpu/bin/python scripts/round3_prefix_train_warmstart.py --epochs 2 --complete-epochs --hours 72 --output "$out" "$@"
mkdir -p "$out/minidev"
cp -n results/round2/a2_minidev/inputs.jsonl "$out/minidev/"
.venv-gpu/bin/python scripts/round3_prefix_eval.py generate --output "$out/minidev" --adapter "$out/final_adapter"
.venv/bin/python scripts/evaluate_bird.py baseline --subset full --inputs "$out/minidev/inputs.jsonl" --predictions "$out/minidev/predictions.jsonl" --output "$out/minidev/evaluation"

.venv/bin/python scripts/round3_prefix_compare_warmstart.py
