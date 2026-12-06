#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if ! command -v uv >/dev/null 2>&1; then
  py=$(command -v python3 || command -v python)
  "$py" -m pip install --user uv
  export PATH="$HOME/.local/bin:$PATH"
fi
exec uv run --no-project --python 3.12 --with numpy==2.2.6 --with scipy==1.15.3 python -m sim.n24.prepare "$@"
