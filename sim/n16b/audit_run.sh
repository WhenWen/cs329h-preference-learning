#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec uv run --no-project --with numpy --with scipy --with matplotlib --with mpmath --with google-cloud-storage --with boto3 python -m sim.n16b.final_read "$@"
