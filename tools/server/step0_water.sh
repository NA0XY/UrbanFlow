#!/bin/bash
# Step 0 (Phase 1b): per-hex water share from OpenStreetMap -> lakes for the hazard engine. ~2-3 min, needs internet.
source "$(dirname "$0")/common.sh"
test -e $WATER && { echo "ERROR: $WATER exists already - nothing to do, go to step 1"; exit 1; }
mkdir -p $P1B
cd $FIX
URBANFLOW_REPO=$FIX DATA_ROOT=$R/local_stage/data $PY tools/build_water_bodies.py --out $WATER 2>&1 \
  | grep -v -i -E "warn|unary_union" | tee $P1B/water_bodies.log
test -s $WATER && echo "STEP 0 DONE: $WATER" || { echo "ERROR: no water table written - send me $P1B/water_bodies.log"; exit 1; }
