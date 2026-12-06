#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if command -v uv >/dev/null 2>&1; then
  exec uv run --with google-cloud-storage python sim/block5/review.py
else
  python3 -m pip install --quiet numpy scipy matplotlib google-cloud-storage
  exec python3 sim/block5/review.py
fi
