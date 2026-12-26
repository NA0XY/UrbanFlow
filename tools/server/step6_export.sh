#!/bin/bash
# Step 6 (Phase 1b): (a) score the new model and the baselines on the held-out 2025 test year at the trained
# lead, (b) export the 21-23 Oct 2025 storm replay for the demo map. ~20 min.
source "$(dirname "$0")/common.sh"
RUN_DIR=$(ls -td $RUNS/bengaluru_openmeteo_${EXP}_* $W/data/experiments/model_outputs/openmeteo/bengaluru_openmeteo_${EXP}_* 2>/dev/null | head -1)
[ -n "$RUN_DIR" ] && [ -f "$RUN_DIR/best_model.pt" ] || { echo "ERROR: no finished $EXP run with best_model.pt under $RUNS"; exit 1; }
OUT=$HOME/urbanflow_demo_export/bengaluru_2025-10-21_to_23_v4
test -e $OUT && { echo "ERROR: $OUT already exists"; exit 1; }
echo "=== (a) held-out 2025 test: GNN vs baselines ($RUN_DIR)"
if [ ! -f "$RUN_DIR/test_eval.json" ]; then
  cd $W && URBANFLOW_REPO=$W DATA_ROOT=$W/data $PY $FIX/tools/evaluate_test_year.py \
    --run_dir "$RUN_DIR" --data_dir $W/data --out "$RUN_DIR/test_eval.json" 2>&1 | grep -v -i warn | tee $FIX/test_eval_v4.log
fi
echo; echo "=== (b) exporting the storm replay"
cd $W
URBANFLOW_REPO=$W DATA_ROOT=$W/data $PY $FIX/tools/export_demo_scenario.py \
  --run_dir "$RUN_DIR" --data_dir $W/data --out_dir $OUT \
  --start_utc 2025-10-21T14:30 --end_utc 2025-10-23T02:30 --mc_samples 20 2>&1 | grep -v -i warn
