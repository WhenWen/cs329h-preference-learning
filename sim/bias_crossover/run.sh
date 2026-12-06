#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if command -v uv >/dev/null 2>&1; then
  exec uv run --with google-cloud-storage python sim/bias_crossover/run.py "$@"
elif command -v python3 >/dev/null 2>&1; then
  python3 -m pip install --quiet numpy scipy matplotlib mpmath google-cloud-storage
  exec python3 sim/bias_crossover/run.py "$@"
else
  echo 'Need uv or python3 on CPU host' >&2
  exit 127
fi
