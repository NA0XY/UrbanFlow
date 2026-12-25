#!/bin/bash
# Step 2 (Phase 1b): (a) dry-run pick on a COPY of config.yaml, (b) physical plausibility + Phase 1b criteria
# on that copy (2022, ~8 min), (c) only if both pass, write the same pick into ~/urbanflow_fix/config.yaml.
source "$(dirname "$0")/common.sh"
# usage: bash step2_pick.sh [calib_csv]   (default calib_v4.csv; always --surrogate)
CSV=${1:-$CALIB.csv}
test -f $FIX/$CSV || { echo "ERROR: $FIX/$CSV not found - calibration has not finished (run status.sh)"; exit 1; }
test -f $FIX/step2_passed_v4 && { echo "ERROR: step 2 already passed ($(cat $FIX/step2_passed_v4)); go to step 3"; exit 1; }
cd $FIX
echo "=== (a) dry-run pick -> $DRYCFG"
[ -f $DRYCFG ] || cp $FIX/config.yaml $DRYCFG
$PY tools/pick_calibration.py --csv $CSV --config $DRYCFG --surrogate | tee $P1B/pick_dryrun_v4.log
grep -q '^DECAY=' $P1B/pick_dryrun_v4.log || { echo "ERROR: no parameters chosen - send me $P1B/pick_dryrun_v4.log"; exit 1; }
echo; echo "=== (b) physical plausibility + Phase 1b criteria on the dry-run config (year 2022, ~8 min)"
if [ ! -f $PLAUS.json ]; then
  URBANFLOW_REPO=$FIX DATA_ROOT=$R/local_stage/data $PY tools/plausibility_checks.py \
    --config $DRYCFG --year 2022 --out $PLAUS.json 2>&1 | grep -v -i warn | tee $PLAUS.log
fi
$PY - <<PYEOF || { echo "Plausibility FAILED: config.yaml NOT changed, do NOT run step 3. Send me $PLAUS.log."; exit 1; }
import json, sys
r = json.load(open("$PLAUS.json"))
bad = []
if r["water_balance"]["runoff_exceeds_rain_hexhours"] != 0: bad.append("runoff exceeded rain")
if not r["rain_response"]["monotonic"]: bad.append("flooding does not increase with rain")
bad += ["phase 1b: " + k for k in r["phase1b_criteria"]["failed"]]
print("PLAUSIBILITY", "FAILED: " + "; ".join(bad) if bad else "PASSED")
sys.exit(1 if bad else 0)
PYEOF
echo; echo "=== (c) applying the same pick to $FIX/config.yaml"
$PY tools/pick_calibration.py --csv $CSV --config $FIX/config.yaml --surrogate | tee $P1B/pick_v4.log
grep '^DECAY=' $P1B/pick_v4.log | cut -d= -f2 > $FIX/decay_v4.txt
cmp -s <(grep -v calibration_note $DRYCFG | sed -n '/^hydrology:/,/^[a-z]/p') <(grep -v calibration_note $FIX/config.yaml | sed -n '/^hydrology:/,/^[a-z]/p') \
  || { echo "ERROR: config.yaml hydrology differs from the checked dry run - send me both files"; exit 1; }
date -u > $FIX/step2_passed_v4
echo "STEP 2 PASSED: decay $(cat $FIX/decay_v4.txt) saved to $FIX/decay_v4.txt"
