#!/usr/bin/env bash
# Quick regression check of the n96 + n97 code only (no render): bash sim/assembly/check97.sh
set -euo pipefail
if command -v uv >/dev/null 2>&1; then PY=(uv run --frozen python); else python3 -m pip install -q numpy matplotlib; PY=(python3); fi
"${PY[@]}" sim/assembly/test96.py
"${PY[@]}" sim/assembly/test97.py
python3 sim/assembly/test94_watch.py
mkdir -p "$LOOP_RUN_DIR"; echo '{"metrics": {"sections_final": null, "check_pass": 1}, "state": {}, "cost": 0.0}' > "$LOOP_RUN_DIR/result.json"
