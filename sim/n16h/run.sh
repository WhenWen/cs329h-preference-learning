#!/usr/bin/env bash
# n16h runner: bash sim/n16h/run.sh <module> [args]; modules: sim.n16h.flow, sim.n16h.games, sim.n16h.read
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --user uv
  export PATH="$HOME/.local/bin:$PATH"
fi
exec uv run --no-project --python 3.12 --with numpy==2.2.6 --with scipy==1.15.3 --with sympy==1.14.0 --with mpmath --with matplotlib --with pandas --with google-cloud-storage python -m "$@"
