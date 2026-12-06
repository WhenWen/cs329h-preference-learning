#!/usr/bin/env bash
# n96 assembly pass on a CPU host: n94 regressions, n93 render, then the n96 additions.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
command -v python3 >/dev/null
python3 sim/assembly/test_snapshot_sources.py
python3 sim/assembly/test94.py
python3 sim/assembly/test94_watch.py
bash sim/assembly/run93.sh
# run93.sh provides numpy/matplotlib (uv environment, or pip into python3).
if command -v uv >/dev/null 2>&1; then PY=(uv run --frozen python); else PY=(python3); fi
"${PY[@]}" sim/assembly/test96.py
"${PY[@]}" sim/assembly/render96.py
