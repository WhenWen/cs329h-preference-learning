#!/usr/bin/env bash
set -euo pipefail
python3 sim/assembly/test_snapshot_sources.py
python3 sim/assembly/test94.py
python3 sim/assembly/test94_watch.py
python3 - <<'PY'
import json, os
from pathlib import Path
(Path(os.environ['LOOP_RUN_DIR'])/'result.json').write_text(json.dumps({
    'metrics': {'source_path_regression_pass': 1, 'score_precedence_regression_pass': 1,
                'watcher_regression_pass': 1}, 'state_variables': {}, 'flags': []}))
PY
