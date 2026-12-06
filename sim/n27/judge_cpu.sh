#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=64 MKL_NUM_THREADS=64 OPENBLAS_NUM_THREADS=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN || true
if ! command -v uv >/dev/null; then
  python3 -m pip install --user uv || python3 -m pip install --user --break-system-packages uv
fi
exec uv run --no-project --python 3.12 --extra-index-url https://download.pytorch.org/whl/cpu \
  --with 'torch==2.9.1+cpu' --with transformers==5.24.1 --with accelerate --with pyarrow \
  --with gcsfs --with scipy --with sympy==1.14.0 \
  python -m sim.n27.cpu_judge "$@"
