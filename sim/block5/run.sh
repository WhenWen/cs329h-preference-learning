#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if command -v uv >/dev/null 2>&1; then
  exec uv run --with google-cloud-storage python sim/block5/run.py "$@"
elif command -v python3 >/dev/null 2>&1; then
  python3 -m pip install --quiet numpy scipy matplotlib google-cloud-storage
  exec python3 sim/block5/run.py "$@"
else
  echo 'Neither uv nor python3 is available on this compute host' >&2
  exit 127
fi
