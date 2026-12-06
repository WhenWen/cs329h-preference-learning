#!/usr/bin/env bash
set -euo pipefail
nvidia-smi
export HF_HOME="${TMPDIR:-/tmp}/n24-hf-cache"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN || true
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  py=$(command -v python3 || command -v python)
  "$py" -m pip install --user uv
fi
module=$1; shift
exec uv run --no-project --python 3.12 --with torch==2.9.1 --with transformers==5.24.1 --with accelerate==1.16.0 --with numpy==2.2.6 --with scipy==1.15.3 --with wandb==0.19.11 --with matplotlib==3.10.3 python -m "$module" "$@"
