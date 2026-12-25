#!/bin/bash
# Step 1 (Phase 1b): calibration grid with pit filling + lakes. Read-only, ~25-30 min, background.
source "$(dirname "$0")/common.sh"
pgrep -f calibrate_hazard.py >/dev/null && { echo "calibration already running"; exit 1; }
test -e $FIX/$CALIB.csv && { echo "ERROR: $FIX/$CALIB.csv exists already"; exit 1; }
test -s $WATER || { echo "ERROR: $WATER missing - run step0_water.sh first"; exit 1; }
cd $FIX
URBANFLOW_REPO=$FIX DATA_ROOT=$R/local_stage/data nohup $PY tools/calibrate_hazard.py \
  --hotspots tools/bengaluru_empirical_ground_truth.geojson --years 2020 2022 2024 \
  --fill_pits --lake_file $WATER --lake_min_fraction 0.5 \
  --drains 0.5 1 2 --decays 0.85 0.92 0.96 0.98 --substeps 1 3 --thresholds 10 15 25 35 50 --workers 12 \
  --out $FIX/$CALIB.csv > $FIX/$CALIB.log 2>&1 < /dev/null &
echo $! > $FIX/$CALIB.pid
echo "started calibration (pit filling + lakes) PID $(cat $FIX/$CALIB.pid); log $FIX/$CALIB.log (~25-30 min)"
