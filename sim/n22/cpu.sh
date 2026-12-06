#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --user uv || python3 -m pip install --user --break-system-packages uv
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec uv run --no-project --python 3.12 --with numpy==2.2.6 --with scipy==1.15.3 --with sympy==1.14.0 --with pyarrow==20.0.0 --with gcsfs --with s3fs --with matplotlib python -m "${N22_CPU_MODULE:-sim.n22.robustness}" "$@"
