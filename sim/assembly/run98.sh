#!/usr/bin/env bash
# n98 assembly pass on a CPU host: the full n97 pass (n93 + n96 + n97), then the n98 05:15 check.
set -euo pipefail
bash sim/assembly/run97.sh
if command -v uv >/dev/null 2>&1; then PY=(uv run --frozen python); else PY=(python3); fi
"${PY[@]}" sim/assembly/check98.py
