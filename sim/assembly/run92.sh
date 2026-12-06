#!/usr/bin/env bash
# n92 assembly pass on a CPU host: n91 figures from the committed snapshot, then n92 agreement/predictions/status.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if command -v uv >/dev/null 2>&1; then PY="uv run --frozen python"; else
  command -v python3 >/dev/null; python3 -m pip install -q numpy matplotlib; PY=python3; fi
$PY sim/assembly/render.py
$PY sim/assembly/render92.py
