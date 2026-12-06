#!/usr/bin/env bash
set -euo pipefail
if command -v uv >/dev/null 2>&1; then PY=(uv run --frozen python); else PY=(python3); fi
# This qualification records the expected pre-fix failure, not a scientific result.
if "${PY[@]}" sim/assembly/test100.py > "$LOOP_RUN_DIR/regression.log" 2>&1; then
  cat "$LOOP_RUN_DIR/regression.log"
  exit 1
fi
cat "$LOOP_RUN_DIR/regression.log"
grep -q 'n100 must not publish READY while n16i is running' "$LOOP_RUN_DIR/regression.log"
printf '%s\n' '{"fraction":1,"metrics":{"expected_gate_failure":1}}' > "$LOOP_RUN_DIR/progress.jsonl"
printf '%s\n' '{"metrics":{"expected_gate_failure":1},"state":{"kind":"pre-fix regression, no scientific inference"},"cost":0,"tracking_url":""}' > "$LOOP_RUN_DIR/result.json"
