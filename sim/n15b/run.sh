#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if command -v uv >/dev/null 2>&1; then
  exec uv run --frozen python -m sim.n15b.run "$@"
fi
command -v python3 >/dev/null
python3 -m pip install -q numpy scipy matplotlib
exec python3 -m sim.n15b.run "$@"
