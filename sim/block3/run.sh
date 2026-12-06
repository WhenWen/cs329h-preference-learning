#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if command -v uv >/dev/null 2>&1; then
  exec uv run --frozen --with google-cloud-storage python "$@"
fi
PY=$(command -v python3 || command -v python)
"$PY" -m venv /tmp/block3-venv
/tmp/block3-venv/bin/python -m pip install numpy scipy pandas matplotlib google-cloud-storage
exec /tmp/block3-venv/bin/python "$@"
