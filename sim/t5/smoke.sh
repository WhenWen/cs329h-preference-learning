#!/bin/bash
# Smoke check of block 6 code: one grid matrix and a few minutes of each search mode.
set -e
R=$LOOP_RUN_DIR
for j in grid random adversarial; do mkdir -p $R/$j; done
LOOP_RUN_DIR=$R/grid bash sim/t5/run.sh sim/t5/grid.py --families F5 --tau 0.05 --workers 4 --limit 1 --budget-h 0.1
LOOP_RUN_DIR=$R/random bash sim/t5/run.sh sim/t5/search.py --mode random --seed 0 --workers 8 --budget-h 0.04
LOOP_RUN_DIR=$R/adversarial bash sim/t5/run.sh sim/t5/search.py --mode adversarial --seed 0 --workers 8 --budget-h 0.04
cp $R/random/result.json $R/result.json
head -c 3000 $R/random/t5c_cells_*.csv
