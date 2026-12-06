#!/usr/bin/env bash
# n29 (E6): circular-triad consistency zeta from saved judge scores. CPU only; reads s3 stores (use cpu-short-east / cpu-cw).
set -euo pipefail
uv run --no-project --python 3.12 --with numpy==2.2.6 --with scipy==1.15.3 --with s3fs --with matplotlib python -m sim.n29.read "$@"
