#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
if command -v uv >/dev/null 2>&1; then
  exec uv run --no-project --with numpy --with scipy --with pandas --with pyarrow --with networkx --with matplotlib --with huggingface-hub --with pypdf python -m "${R7_MODULE:-sim.r7.latent}" "$@"
fi
if command -v python3 >/dev/null 2>&1; then
  python3 -m venv /tmp/r7-latent-env
  /tmp/r7-latent-env/bin/python -m pip install -q numpy scipy pandas pyarrow networkx matplotlib huggingface-hub pypdf
  exec /tmp/r7-latent-env/bin/python -m "${R7_MODULE:-sim.r7.latent}" "$@"
fi
echo 'No supported Python bootstrap found' >&2
exit 1
