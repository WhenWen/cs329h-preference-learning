#!/usr/bin/env bash
# usage: bash real/r6.sh [r6_criteria args...]   (R6 criteria as voters, node n17)
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_DISABLE_TELEMETRY=1
if command -v uv >/dev/null 2>&1; then
  exec uv run --frozen python -m real.r6_criteria "$@"
fi
python3 -m pip install -q numpy scipy pandas matplotlib networkx pyarrow huggingface_hub
exec python3 -m real.r6_criteria "$@"
