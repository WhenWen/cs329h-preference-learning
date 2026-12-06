#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if command -v uv >/dev/null 2>&1; then
  exec uv run --frozen python -m sim.n19b.review "$@"
fi
py=$(command -v python3 || command -v python)
exec "$py" -m sim.n19b.review "$@"
