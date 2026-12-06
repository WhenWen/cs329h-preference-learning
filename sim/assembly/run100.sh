#!/usr/bin/env bash
set -euo pipefail
command -v python3 >/dev/null
bash sim/assembly/run99.sh
if command -v uv >/dev/null 2>&1; then PY=(uv run --frozen python); else PY=(python3); fi
"${PY[@]}" sim/assembly/test100.py
"${PY[@]}" sim/assembly/render100.py
