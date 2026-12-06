#!/bin/bash
# usage: bash sim/n12/run.sh [mtbench_cycles.py args...]
set -euo pipefail
export HF_HUB_DISABLE_TELEMETRY=1
if command -v uv >/dev/null 2>&1; then
  exec uv run --frozen python sim/n12/mtbench_cycles.py "$@"
else
  exec python3 sim/n12/mtbench_cycles.py "$@"
fi
