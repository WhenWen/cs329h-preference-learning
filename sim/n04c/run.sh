#!/usr/bin/env bash
# One BLAS thread per worker: the script parallelizes with multiprocessing.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if command -v uv >/dev/null 2>&1; then
  exec uv run --no-project --with numpy --with scipy --with matplotlib python "$@"
fi
py=$(command -v python3 || command -v python || true)
[ -n "$py" ] || { echo 'No Python interpreter on compute host' >&2; exit 1; }
"$py" -c 'import numpy, scipy'
exec "$py" "$@"
