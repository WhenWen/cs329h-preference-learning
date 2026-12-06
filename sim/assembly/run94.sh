#!/usr/bin/env bash
set -euo pipefail
command -v python3 >/dev/null
python3 sim/assembly/test_snapshot_sources.py
python3 sim/assembly/test94.py
python3 sim/assembly/test94_watch.py
bash sim/assembly/run93.sh
