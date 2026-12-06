#!/bin/bash
# usage: bash sim/n02/run.sh [block2.py args...]
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if command -v uv >/dev/null 2>&1; then
  uv run --frozen python sim/n02/block2.py "$@"
else
  python3 sim/n02/block2.py "$@"
fi
