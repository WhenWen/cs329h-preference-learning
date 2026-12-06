#!/bin/bash
# quick end-to-end check of every mode on one cell, short horizons
set -e
bash sim/n15/run.sh discrete --smoke --signal ipo --family F1 --cap 3000 --workers 8
bash sim/n15/run.sh discrete --smoke --signal dpo --family F3 --cap 3000 --workers 8
bash sim/n15/run.sh flow --smoke --family F1 --flow-cap 500 --flow-speed-T 200 --flow-avg-T 500 --workers 8
