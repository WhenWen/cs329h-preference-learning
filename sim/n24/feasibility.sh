#!/usr/bin/env bash
set -euo pipefail
mkdir -p "$LOOP_RUN_DIR/encoding"
LOOP_RUN_DIR="$LOOP_RUN_DIR/encoding" bash sim/n24/run_gpu.sh sim.n24.encode
cp "$LOOP_RUN_DIR/encoding/features_rev74.npz" sim/n24/data/features_rev74.npz
cp "$LOOP_RUN_DIR/encoding/features_rev74.npz" "$LOOP_RUN_DIR/features_rev74.npz"
exec timeout 1150 bash sim/n24/run_gpu.sh sim.n24.train --check
