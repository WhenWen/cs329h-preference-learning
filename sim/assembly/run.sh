#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if command -v uv >/dev/null 2>&1; then
  exec uv run --frozen python sim/assembly/render.py
fi
command -v python3 >/dev/null
python3 -m pip install numpy matplotlib
exec python3 sim/assembly/render.py
