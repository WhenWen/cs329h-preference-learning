#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if command -v uv >/dev/null 2>&1; then
  PY=(uv run --frozen python)
else
  command -v python3 >/dev/null
  python3 -m pip install -q numpy matplotlib
  PY=(python3)
fi
"${PY[@]}" sim/assembly/test93.py
"${PY[@]}" sim/assembly/test_rescore93.py
ASSEMBLY_PROGRESS_SCALE=0.7 "${PY[@]}" sim/assembly/render.py
"${PY[@]}" sim/assembly/render93.py
