#!/usr/bin/env bash
# Run on a GenAI-ECE host. Uses the CUDA venv shared with the wireless-simulation
# project (/ssd1/rk32245/venv: torch cu128 + numpy); creates it only if it is missing,
# so it never reinstalls packages under a job that is using it.
set -euo pipefail

VENV=${GENAI_VENV:-/ssd1/rk32245/venv}
CHECK='import torch, numpy; print("torch", torch.__version__, "CUDA build", torch.version.cuda, "CUDA available", torch.cuda.is_available())'
if [[ -x $VENV/bin/python ]] && "$VENV/bin/python" -c "$CHECK"; then
  exit 0
fi
python3 -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install 'torch>=2.2,<3' --index-url https://download.pytorch.org/whl/cu128
"$VENV/bin/python" -m pip install 'numpy>=1.24' 'matplotlib>=3.5'
"$VENV/bin/python" -c "$CHECK"
