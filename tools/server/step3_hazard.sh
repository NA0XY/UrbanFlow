#!/bin/bash
# Step 3 (Phase 1b): regenerate all hazard years + labels with the checked physics into a NEW folder (v4). Background.
source "$(dirname "$0")/common.sh"
test -f $FIX/step2_passed_v4 || { echo "ERROR: step2_pick.sh has not passed"; exit 1; }
test -e $V4 && { echo "ERROR: $V4 already exists - not overwriting. Ask before reusing it."; exit 1; }
grep -q 'fill_pits: true' $FIX/config.yaml || { echo "ERROR: config.yaml has no 'fill_pits: true' - step 2 did not apply"; exit 1; }
FREE_GB=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)
[ "$FREE_GB" -lt 12 ] && { echo "ERROR: only ${FREE_GB} GB free; need >= 12 GB"; exit 1; }
DECAY=$(cat $FIX/decay_v4.txt)
cd $FIX
URBANFLOW_HAZARD_CONFIG=$FIX/config.yaml DATA_ROOT=$R/local_stage/data nohup $PY data_pipeline/hazard_engine.py \
  --city bengaluru --source openmeteo --decay "$DECAY" --output_root $V4 --workers 8 > $FIX/hazard_v4.log 2>&1 < /dev/null &
echo $! > $FIX/hazard_v4.pid
echo "started hazard regeneration PID $(cat $FIX/hazard_v4.pid) with decay=$DECAY (free disk ${FREE_GB} GB)"
echo "log: $FIX/hazard_v4.log  (about 1 h; check with status.sh)"
