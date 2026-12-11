#!/bin/bash
# Step 3: regenerate all hazard years + labels with the calibrated physics into a NEW folder (v3). Runs in background.
source "$(dirname "$0")/common.sh"
test -s $FIX/decay.txt || { echo "ERROR: run step2_pick.sh first"; exit 1; }
test -e $V3 && { echo "ERROR: $V3 already exists - not overwriting. Ask before reusing it."; exit 1; }
FREE_GB=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)
[ "$FREE_GB" -lt 12 ] && { echo "ERROR: only ${FREE_GB} GB free; need >= 12 GB"; exit 1; }
DECAY=$(cat $FIX/decay.txt)
cd $FIX
DATA_ROOT=$R/local_stage/data nohup $PY data_pipeline/hazard_engine.py --city bengaluru --source openmeteo \
  --decay "$DECAY" --output_root $V3 --workers 8 > $FIX/hazard_v3.log 2>&1 < /dev/null &
echo $! > $FIX/hazard_v3.pid
echo "started hazard regeneration PID $(cat $FIX/hazard_v3.pid) with decay=$DECAY (free disk ${FREE_GB} GB)"
echo "log: $FIX/hazard_v3.log  (about 45-60 min; check with status.sh)"
