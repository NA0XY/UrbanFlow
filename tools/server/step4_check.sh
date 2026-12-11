#!/bin/bash
# Step 4: check the new labels (trainable, no artefacts) and run the physical plausibility checks;
# only if both pass, point the training data root at the new labels. ~10 min.
source "$(dirname "$0")/common.sh"
if [ -f $FIX/hazard_v3.pid ] && kill -0 $(cat $FIX/hazard_v3.pid) 2>/dev/null; then
  echo "ERROR: hazard regeneration still running (PID $(cat $FIX/hazard_v3.pid))"; exit 1; fi
grep -q "Hazard Engine complete" $FIX/hazard_v3.log || { echo "ERROR: hazard_v3.log has no 'Hazard Engine complete' - it failed; send me the last 40 lines"; exit 1; }
$PY $FIX/tools/check_labels.py $V3_LABELS 2>&1 | grep -v -i warn | tee $FIX/check_v3.log
grep -q "LABEL CHECK PASSED" $FIX/check_v3.log || { echo "Labels failed the check: do NOT train. Send me check_v3.log."; exit 1; }
echo; echo "=== physical plausibility checks (year 2022, ~8 min)"
if [ ! -f $FIX/plausibility_2022.json ]; then
  cd $FIX && URBANFLOW_REPO=$FIX DATA_ROOT=$R/local_stage/data $PY tools/plausibility_checks.py \
    --config config.yaml --year 2022 --out $FIX/plausibility_2022.json 2>&1 | grep -v -i warn | tee $FIX/plausibility_2022.log
fi
$PY - <<PYEOF || { echo "Plausibility check FAILED: do NOT train. Send me plausibility_2022.log."; exit 1; }
import json, sys
r = json.load(open("$FIX/plausibility_2022.json"))
bad = []
if r["water_balance"]["runoff_exceeds_rain_hexhours"] != 0: bad.append("runoff exceeded rain")
if not r["rain_response"]["monotonic"]: bad.append("flooding does not increase with rain")
if r["terrain"]["auc_ever_flooded"]["upstream_area"] < 0.5: bad.append("floods not where water collects")
print("PLAUSIBILITY", "FAILED: " + "; ".join(bad) if bad else "PASSED")
sys.exit(1 if bad else 0)
PYEOF
ln -sfn $V3 $R/local_stage/data_v2/hydrologic_components
date -u > $FIX/step4_passed
echo "training labels now -> $(readlink $R/local_stage/data_v2/hydrologic_components)"
