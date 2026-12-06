#!/usr/bin/env bash
# n102 final read (CPU, cpu-short-east: reads the s3 exchanges). usage: bash sim/n102/run_read.sh [read.py | n16i_read_now.py]
set -euo pipefail
root=$(pwd)
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --user -q uv 2>/dev/null || python3 -m pip install --user --break-system-packages -q uv 2>/dev/null \
    || (command -v curl >/dev/null && curl -LsSf https://astral.sh/uv/install.sh | sh) || true
fi
command -v uv >/dev/null 2>&1 || { echo 'n102/run_read.sh: could not install uv' >&2; exit 2; }
cd "$root/sim/n102/snap/514b9ffd"
exec uv run --no-project --python 3.12 --with numpy==2.2.6 --with scipy==1.15.3 --with sympy==1.14.0 \
  --with matplotlib --with s3fs --with fsspec python "$root/sim/n102/${1:-read.py}"
