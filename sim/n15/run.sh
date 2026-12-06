#!/bin/bash
# usage: bash sim/n15/run.sh <args to sim/n15/compare.py>
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if command -v uv >/dev/null 2>&1; then
  uv run --frozen python sim/n15/compare.py "$@"
else
  python3 -m pip install -q numpy scipy >/dev/null 2>&1 || true
  python3 sim/n15/compare.py "$@"
fi
