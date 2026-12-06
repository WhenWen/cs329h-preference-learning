#!/usr/bin/env bash
set -euo pipefail
# Every production arm qualifies the exact code snapshot it will execute.
bash sim/block08/launch.sh sim.block08.check
# A qualification result must never masquerade as a completed experiment.
rm -- "${LOOP_RUN_DIR:?}/result.json"
exec bash sim/block08/launch.sh sim.block08.experiment "$@"
