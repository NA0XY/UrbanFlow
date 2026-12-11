#!/bin/bash
# Step 2: choose drain/decay/threshold from the calibration table and write them into ~/urbanflow_fix/config.yaml
source "$(dirname "$0")/common.sh"
set -e
# usage: bash step2_pick.sh [calib_csv] [--surrogate]   (default csv: calib_v3.csv)
CSV=${1:-calib_v3.csv}; MODE=${2:-}
test -f $FIX/$CSV || { echo "ERROR: $FIX/$CSV not found - calibration has not finished (run status.sh)"; exit 1; }
cd $FIX
$PY tools/pick_calibration.py --csv $CSV --config config.yaml $MODE | tee $FIX/pick_v1.log
grep -q '^DECAY=' $FIX/pick_v1.log || { echo "ERROR: no parameters chosen - send me pick_v1.log"; exit 1; }
grep '^DECAY=' $FIX/pick_v1.log | cut -d= -f2 > $FIX/decay.txt
echo "saved decay $(cat $FIX/decay.txt) to $FIX/decay.txt"
