#!/usr/bin/env bash
# usage: bash sim/r3/run.sh [run_r3 args...]   (block 11 / node n11)
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_DISABLE_TELEMETRY=1
if command -v uv >/dev/null 2>&1; then
  exec uv run --frozen python -m sim.r3.run_r3 "$@"
fi
python3 -m pip install -q numpy scipy pandas matplotlib networkx pyarrow huggingface_hub
exec python3 -m sim.r3.run_r3 "$@"
