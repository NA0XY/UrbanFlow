#!/bin/bash
# One-shot status of every retrain step (Phase 1b names). Safe to run any time.
source "$(dirname "$0")/common.sh"
alive() { [ -f "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null; }

echo "=== 0. water bodies ($WATER)"
[ -s $WATER ] && grep -E "water share >= 0.50|wrote" $P1B/water_bodies.log 2>/dev/null || echo "not done"

echo "=== 1. calibration ($FIX/$CALIB.log, pit filling + lakes)"
if alive $FIX/$CALIB.pid; then echo "RUNNING (PID $(cat $FIX/$CALIB.pid))"; fi
if [ -f $FIX/$CALIB.csv ]; then echo "DONE: $CALIB.csv written"
elif [ -f $FIX/$CALIB.log ]; then grep -v -i warn $FIX/$CALIB.log | tail -3
else echo "not started"; fi

echo "=== 2. pick + plausibility"
[ -f $P1B/pick_dryrun_v4.log ] && grep -E "Chosen|rate per year|DEM pits" $P1B/pick_dryrun_v4.log || echo "pick not done"
[ -f $PLAUS.log ] && grep -E "share of all flood-hours|halves:|upstream_area|PHASE 1B CRITERIA" $PLAUS.log
[ -f $FIX/step2_passed_v4 ] && echo "STEP 2 PASSED" || echo "step 2 not passed yet"

echo "=== 3. hazard v4 regeneration"
if alive $FIX/hazard_v4.pid; then echo "RUNNING (PID $(cat $FIX/hazard_v4.pid))"; fi
[ -f $FIX/hazard_v4.log ] && { tail -c 400 $FIX/hazard_v4.log | tr '\r' '\n' | tail -3; echo; ls $V4_LABELS 2>/dev/null | grep -c '^hazard_.*parquet$' | sed 's/^/year files written: /'; } || echo "not started"

echo "=== 4. label check"
[ -f $FIX/check_v4.log ] && tail -2 $FIX/check_v4.log || echo "label check not done"
[ -f $FIX/step4_passed_v4 ] && echo "STEP 4 PASSED" || echo "step 4 not passed yet"

echo "=== 5. training ($W/train_v4.log, $EXP, lead $LEAD h)"
if alive $W/train_v4.pid; then echo "RUNNING (PID $(cat $W/train_v4.pid))"; elif [ -f $W/train_v4.log ]; then echo "not running (finished or crashed)"; else echo "not started"; fi
if [ -f $W/train_v4.log ]; then
  grep -E "Epoch [0-9]+/[0-9]+ done|\[phys:|f1@0.5=|best_model.pt =|Training for .* complete|Traceback|Error" $W/train_v4.log | tail -8
  echo "--- last line:"; tail -c 300 $W/train_v4.log | tr '\r' '\n' | tail -1
fi

echo "=== 6. test-year evaluation"
[ -f $FIX/test_eval_v4.log ] && sed -n '/^TEST/,$p' $FIX/test_eval_v4.log || echo "not done"

echo "=== GPU / disk"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
df -h ~ | tail -1
