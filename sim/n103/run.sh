#!/usr/bin/env bash
# n103 runner: pinned environment, as sim/n23/run.sh.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --user uv
  export PATH="$HOME/.local/bin:$PATH"
fi
exec uv run --no-project --python 3.12 --with numpy==2.2.6 --with scipy==1.15.3 --with networkx --with mpmath --with matplotlib --with pandas --with google-cloud-storage --with gcsfs --with pyarrow python -m sim.n103.law "$@"
