#!/usr/bin/env bash
# n20 arms. Usage: bash sim/n20/run.sh {run,size,repro,read,selftest} [DATASET] [options]
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
if command -v uv >/dev/null 2>&1; then
  exec uv run --frozen --with google-cloud-storage python -m sim.n20.xtest "$@"
fi
command -v python3 >/dev/null
python3 -m venv /tmp/n20-env
/tmp/n20-env/bin/python -m pip install -q numpy scipy pandas pyarrow matplotlib huggingface-hub google-cloud-storage
exec /tmp/n20-env/bin/python -m sim.n20.xtest "$@"
