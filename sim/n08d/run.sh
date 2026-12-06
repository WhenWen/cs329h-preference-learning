#!/usr/bin/env bash
# n08d entry point on compute hosts: bash sim/n08d/run.sh <mode> --arm NAME [options]
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
command -v uv >/dev/null || { echo 'uv is required on the compute host' >&2; exit 127; }
exec uv run --no-project --python 3.12 \
  --index https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match \
  --with torch==2.5.1+cpu --with numpy==2.2.6 --with scipy==1.15.3 \
  --with pandas==2.2.3 --with matplotlib==3.10.3 --with wandb==0.19.11 \
  --with google-cloud-storage==3.1.0 \
  python -m sim.n08d.run "$@"
