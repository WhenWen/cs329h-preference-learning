#!/usr/bin/env bash
# n97 assembly pass on a CPU host: the full n96 pass, then the n97 additions and READY gate.
set -euo pipefail
bash sim/assembly/run96.sh
if command -v uv >/dev/null 2>&1; then PY=(uv run --frozen python); else PY=(python3); fi
"${PY[@]}" sim/assembly/test97.py
"${PY[@]}" sim/assembly/render97.py
