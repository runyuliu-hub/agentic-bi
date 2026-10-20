#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-data}"
if [[ "$MODE" != "data" && "$MODE" != "gpu" ]]; then
  echo "Usage: $0 [data|gpu]" >&2
  exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

"$PYTHON_BIN" - <<'PY'
import sys
if not ((3, 10) <= sys.version_info[:2] < (3, 13)):
    raise SystemExit("Python 3.10-3.12 is required")
PY

if [[ "$MODE" == "gpu" ]]; then
  VENV="$ROOT/.venv-gpu"
else
  VENV="$ROOT/.venv"
fi

if [[ ! -d "$VENV" ]]; then
  if [[ "$MODE" == "gpu" ]]; then
    "$PYTHON_BIN" -m venv --system-site-packages "$VENV"
  else
    "$PYTHON_BIN" -m venv "$VENV"
  fi
fi

source "$VENV/bin/activate"
python -m pip install --upgrade pip setuptools wheel
python -m pip install "$ROOT[dev,notebook]"

if [[ "$MODE" == "gpu" ]]; then
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "GPU mode requires an NVIDIA instance with a working driver." >&2
    exit 1
  fi
  if ! python -c 'import torch; assert torch.cuda.is_available()' 2>/dev/null; then
    echo "PyTorch CUDA is not ready. Install the PyTorch wheel matching this EC2 CUDA driver, then rerun." >&2
    exit 1
  fi
  python -m pip install "$ROOT[ml]"
fi

echo "Ready. Activate with: source $VENV/bin/activate"

