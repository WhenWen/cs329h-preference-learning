#!/usr/bin/env bash
set -euo pipefail
export R2_MODULE=sim.r2.graph_experiment
exec bash sim/r2/run.sh "$@"
