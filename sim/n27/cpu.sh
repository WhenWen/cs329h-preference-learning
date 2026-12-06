#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN || true
if ! command -v uv >/dev/null; then
  python3 -m pip install --user uv || python3 -m pip install --user --break-system-packages uv
fi
exec uv run --no-project --python 3.12 --with numpy --with scipy --with sympy==1.14.0 --with pyarrow --with huggingface_hub --with s3fs --with gcsfs --with matplotlib python -m "$@"
