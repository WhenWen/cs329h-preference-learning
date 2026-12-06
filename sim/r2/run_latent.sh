#!/usr/bin/env bash
# n10b latent voter groups: unit tests, then the requested mode.
set -euo pipefail
R2_MODULE=unittest bash sim/r2/run.sh -v sim.r2.test_latent
export R2_MODULE=sim.r2.latent
exec bash sim/r2/run.sh "$@"
