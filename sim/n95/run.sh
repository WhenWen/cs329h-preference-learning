#!/usr/bin/env bash
# n95 real-data qualification arms. Usage: bash sim/n95/run.sh DATASET [crossfit.py options]
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
if command -v uv >/dev/null 2>&1; then
  exec uv run --frozen python -m sim.n95.crossfit "$@"
fi
command -v python3 >/dev/null
python3 -m venv /tmp/n95-env
/tmp/n95-env/bin/python -m pip install -q numpy scipy pandas pyarrow networkx matplotlib huggingface-hub
exec /tmp/n95-env/bin/python -m sim.n95.crossfit "$@"
