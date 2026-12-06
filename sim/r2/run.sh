#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
if command -v uv >/dev/null 2>&1; then
  exec uv run --no-project --with numpy --with scipy --with pandas --with pyarrow --with networkx --with matplotlib --with huggingface-hub --with google-cloud-storage python -m "${R2_MODULE:-sim.r2.experiment}" "$@"
fi
if command -v python3 >/dev/null 2>&1; then
  python3 -m venv /tmp/r2-env
  /tmp/r2-env/bin/python -m pip install -q numpy scipy pandas pyarrow networkx matplotlib huggingface-hub google-cloud-storage
  exec /tmp/r2-env/bin/python -m "${R2_MODULE:-sim.r2.experiment}" "$@"
fi
printf '%s\n' 'No supported Python bootstrap found' >&2
exit 1
