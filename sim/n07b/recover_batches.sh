#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
uv run --with numba==0.68.1 --with google-cloud-storage --with threadpoolctl python -m unittest sim.n07b.test_recover_batches
exec uv run --with numba==0.68.1 --with google-cloud-storage --with threadpoolctl python sim/n07b/recover_batches.py "$@"
