#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec uv run --no-project --python 3.12 --with numpy==2.2.6 --with matplotlib==3.10.3 python -m sim.n24.read "$@"
