#!/usr/bin/env bash
# Smoke check: a few systems of each kind, short budget.
set -euo pipefail
R=$LOOP_RUN_DIR
mkdir -p $R/a $R/b
LOOP_RUN_DIR=$R/a bash sim/n04c/run.sh sim/n04c/damped.py --families F1 --taus 0.1 --workers 8 --limit 6 --budget-h 0.1 --tag smokeF1 &
LOOP_RUN_DIR=$R/b bash sim/n04c/run.sh sim/n04c/damped.py --families F5 F3 --taus 0.05 --workers 8 --budget-h 0.1 --tag smokeF5 &
wait
cp $R/b/result.json $R/result.json
