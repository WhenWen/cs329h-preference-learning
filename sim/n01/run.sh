#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if command -v uv >/dev/null 2>&1; then
  exec uv run --frozen --with google-cloud-storage python -m sim.n01.experiment "$@"
fi
command -v python3 >/dev/null
python3 -m pip install numpy scipy pandas matplotlib google-cloud-storage
exec python3 -m sim.n01.experiment "$@"
