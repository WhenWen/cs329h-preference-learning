#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
if ! command -v uv >/dev/null 2>&1; then
  echo 'Required uv executable is missing on this compute host' >&2
  exit 127
fi
exec uv run --no-project --python 3.12 --with numpy==2.2.6 --with scipy==1.15.3 --with matplotlib==3.10.3 --with google-cloud-storage==3.1.0 python "$@"
