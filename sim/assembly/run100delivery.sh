#!/usr/bin/env bash
set -euo pipefail
bash sim/assembly/run100.sh
if command -v uv >/dev/null 2>&1; then PY=(uv run --frozen python); else PY=(python3); fi
"${PY[@]}" sim/assembly/test_delivery100.py
"${PY[@]}" sim/assembly/delivery100.py
