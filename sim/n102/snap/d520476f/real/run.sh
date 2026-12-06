#!/bin/bash
# usage: bash real/run.sh <script.py> [args...]   (uses the project's uv environment when present)
set -e
if command -v uv >/dev/null 2>&1; then
  uv run --frozen python "$@"
elif [ -x .venv/bin/python ]; then
  .venv/bin/python "$@"
else
  python3 "$@"
fi
