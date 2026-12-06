#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if command -v uv >/dev/null 2>&1; then
  exec uv run --no-project --with numpy --with scipy --with google-cloud-storage python "$@"
fi
if command -v python3 >/dev/null 2>&1; then
  py=python3
elif command -v python >/dev/null 2>&1; then
  py=python
else
  echo 'No Python interpreter on compute host' >&2
  exit 1
fi
"$py" -c 'import numpy, scipy, google.cloud.storage'
exec "$py" "$@"
