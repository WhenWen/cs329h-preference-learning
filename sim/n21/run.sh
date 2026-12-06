#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
if command -v uv >/dev/null 2>&1; then
  exec uv run --frozen --with google-cloud-storage --with s3fs --with gcsfs timeout 1200 python -m sim.n21.experiment "$@"
fi
command -v python3 >/dev/null
python3 -m venv /tmp/n21-env
/tmp/n21-env/bin/python -m pip install -q numpy scipy pandas pyarrow huggingface-hub google-cloud-storage matplotlib s3fs gcsfs
exec timeout 1200 /tmp/n21-env/bin/python -m sim.n21.experiment "$@"
