#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${N16_THREADS:-8}
export MKL_NUM_THREADS=$OMP_NUM_THREADS
if ! command -v uv >/dev/null 2>&1; then
  if command -v python3 >/dev/null 2>&1; then
    python3 -m pip install --user uv
    export PATH="$HOME/.local/bin:$PATH"
  else
    echo 'No python3 or uv runtime' >&2
    exit 1
  fi
fi
mode=$1
shift
if [ "$mode" = prepare ] || [ "$mode" = check ]; then
  exec uv run --no-project --python 3.12 --with sympy==1.14.0 --with numpy==2.2.6 --with scipy==1.15.3 --with pyarrow==20.0.0 --with pypdf==6.4.0 python -m "sim.n16.$mode" "$@"
fi
if [ "$mode" = cpu ]; then
  torch_args=(--with torch==2.7.1+cpu --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match)
elif command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  torch_args=(--with torch==2.7.1)
else
  export PJRT_DEVICE=TPU
  export XLA_USE_SPMD=1
  torch_args=(--with torch==2.7.0 --with 'torch_xla[tpu]==2.7.0')
fi
exec uv run --no-project --python 3.12 "${torch_args[@]}" --with transformers==4.57.3 --with accelerate==1.12.0 --with sympy==1.14.0 --with numpy==2.2.6 --with scipy==1.15.3 --with sentencepiece==0.2.1 --with pyarrow==20.0.0 --with gcsfs --with s3fs python -m "${N16_MODULE:-sim.n16.run}" "$@"
