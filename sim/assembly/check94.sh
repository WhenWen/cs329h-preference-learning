#!/usr/bin/env bash
set -euo pipefail
command -v python3 >/dev/null
python3 sim/assembly/test94.py
python3 sim/assembly/test94_watch.py
python3 - <<'PY'
import json, os
from pathlib import Path
out=Path(os.environ['LOOP_RUN_DIR'])
(out/'progress.jsonl').write_text(json.dumps({'fraction':1.,'metrics':{'code_check_pass':1}})+'\n')
(out/'result.json').write_text(json.dumps({'metrics':{'code_check_pass':1},'state':{},'cost':0.,'tracking_url':''}))
PY
