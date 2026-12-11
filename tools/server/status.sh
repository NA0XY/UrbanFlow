#!/bin/bash
# One-shot status of every retrain step. Safe to run any time.
source "$(dirname "$0")/common.sh"
alive() { [ -f "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null; }

echo "=== 1. calibration (~/urbanflow_fix/calib_v3.log, with routing passes)"
if pgrep -f calibrate_hazard.py >/dev/null; then echo "RUNNING"; else echo "not running"; fi
[ -f $FIX/calib_v3.csv ] && echo "DONE: calib_v3.csv written" || grep -v -i warn $FIX/calib_v3.log 2>/dev/null | tail -3

echo "=== 2. picked parameters"
[ -f $FIX/pick_v1.log ] && grep -E "Chosen|rate per year|DECAY" $FIX/pick_v1.log || echo "not done"

echo "=== 3. hazard v3 regeneration"
if alive $FIX/hazard_v3.pid; then echo "RUNNING (PID $(cat $FIX/hazard_v3.pid))"; fi
[ -f $FIX/hazard_v3.log ] && { tail -c 400 $FIX/hazard_v3.log | tr '\r' '\n' | tail -3; echo; ls $V3_LABELS 2>/dev/null | grep -c '^hazard_.*parquet$' | sed 's/^/year files written: /'; } || echo "not started"

echo "=== 4. label check + plausibility"
[ -f $FIX/check_v3.log ] && tail -2 $FIX/check_v3.log || echo "label check not done"
[ -f $FIX/plausibility_2022.log ] && grep -E "increases with rain|upstream_area|runoff > rain" $FIX/plausibility_2022.log
[ -f $FIX/step4_passed ] && echo "STEP 4 PASSED" || echo "step 4 not passed yet"

echo "=== 5. training ($W/train_v3.log)"
if alive $W/train_v3.pid; then echo "RUNNING (PID $(cat $W/train_v3.pid))"; elif [ -f $W/train_v3.log ]; then echo "not running (finished or crashed)"; else echo "not started"; fi
if [ -f $W/train_v3.log ]; then
  grep -E "Epoch [0-9]+/[0-9]+ done|\[phys:|f1@0.5=|best_model.pt =|Training for .* complete|Traceback|Error" $W/train_v3.log | tail -8
  echo "--- last line:"; tail -c 300 $W/train_v3.log | tr '\r' '\n' | tail -1
fi

echo "=== 6. test-year evaluation"
[ -f $FIX/test_eval.log ] && sed -n '/^TEST/,$p' $FIX/test_eval.log || echo "not done"

echo "=== GPU / disk"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
df -h ~ | tail -1
