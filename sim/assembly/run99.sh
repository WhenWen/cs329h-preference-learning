#!/usr/bin/env bash
set -euo pipefail
bash sim/assembly/run98.sh
if command -v uv >/dev/null 2>&1; then PY=(uv run --frozen python); else PY=(python3); fi
"${PY[@]}" sim/assembly/test99.py
"${PY[@]}" sim/assembly/render99.py
