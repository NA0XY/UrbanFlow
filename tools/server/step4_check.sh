#!/bin/bash
# Step 4 (Phase 1b): check the new labels (trainable, no artefacts); only if they pass, point the training
# data root at v4. The physical plausibility checks already ran in step 2 (same physics). ~3 min.
source "$(dirname "$0")/common.sh"
if [ -f $FIX/hazard_v4.pid ] && kill -0 $(cat $FIX/hazard_v4.pid) 2>/dev/null; then
  echo "ERROR: hazard regeneration still running (PID $(cat $FIX/hazard_v4.pid))"; exit 1; fi
grep -q "Hazard Engine complete" $FIX/hazard_v4.log || { echo "ERROR: hazard_v4.log has no 'Hazard Engine complete' - it failed; send me the last 40 lines"; exit 1; }
test -f $FIX/step2_passed_v4 || { echo "ERROR: step 2 has not passed"; exit 1; }
$PY $FIX/tools/check_labels.py $V4_LABELS 2>&1 | grep -v -i warn | tee $FIX/check_v4.log
grep -q "LABEL CHECK PASSED" $FIX/check_v4.log || { echo "Labels failed the check: do NOT train. Send me check_v4.log."; exit 1; }
echo "routing used: $(cat $V4_LABELS/routing_setup.json | tr -d '\n ' | cut -c1-300)"
ln -sfn $V4 $R/local_stage/data_v2/hydrologic_components
date -u > $FIX/step4_passed_v4
echo "training labels now -> $(readlink $R/local_stage/data_v2/hydrologic_components)"
