#!/usr/bin/env bash
# n19 runner: compute hosts only.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_DISABLE_PROGRESS_BARS=1
if command -v uv >/dev/null 2>&1; then
  exec uv run --frozen python -m sim.n19.rapidata "$@"
fi
py=$(command -v python3 || command -v python)
"$py" -c 'import numpy, scipy, pyarrow, huggingface_hub' 2>/dev/null || "$py" -m pip install -q numpy scipy pyarrow huggingface_hub matplotlib mpmath
exec "$py" -m sim.n19.rapidata "$@"
