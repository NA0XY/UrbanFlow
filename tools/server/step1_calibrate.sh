#!/bin/bash
# Step 1: calibration grid incl. routing passes per hour. Read-only, ~15 min, background.
source "$(dirname "$0")/common.sh"
pgrep -f calibrate_hazard.py >/dev/null && { echo "calibration already running"; exit 1; }
test -e $FIX/calib_v3.csv && { echo "ERROR: $FIX/calib_v3.csv exists already"; exit 1; }
cd $FIX
URBANFLOW_REPO=$FIX DATA_ROOT=$R/local_stage/data nohup $PY tools/calibrate_hazard.py \
  --hotspots tools/bengaluru_empirical_ground_truth.geojson --years 2020 2022 2024 \
  --drains 0.5 1 2 --decays 0.85 0.92 0.96 --substeps 1 3 --thresholds 10 15 25 50 --workers 12 \
  --out $FIX/calib_v3.csv > $FIX/calib_v3.log 2>&1 < /dev/null &
echo "started wide calibration PID $!; log $FIX/calib_v3.log (~15 min)"
