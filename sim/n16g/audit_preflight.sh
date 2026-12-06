#!/usr/bin/env bash
set -euo pipefail
uv run --no-project --python 3.12 --with numpy==2.2.6 --with scipy==1.15.3 --with s3fs --with matplotlib python -m sim.n16g.unit_audit "$@"
