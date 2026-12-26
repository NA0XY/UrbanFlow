#!/bin/bash
# Step 8: (a) score gatv2_lead3_rain_v5 on 2025 against baselines that get the same rain, (b) print it next to
# v4 (no rain forecast), (c) export the 21-23 Oct 2025 storm replay. About 30-40 min.
source "$HOME/urbanflow_fix/common.sh"
W5=$HOME/urbanflow_train_v5; EXP5=gatv2_lead3_rain_v5
if [ -f $W5/train_v5.pid ] && kill -0 $(cat $W5/train_v5.pid) 2>/dev/null; then echo "ERROR: training still running"; exit 1; fi
grep -q "Training for gatv2 complete" $W5/train_v5.log 2>/dev/null || { echo "ERROR: step 7 has not finished"; exit 1; }
RUN_DIR=$(ls -td $RUNS/bengaluru_openmeteo_${EXP5}_* 2>/dev/null | head -1)
[ -n "$RUN_DIR" ] && [ -f "$RUN_DIR/best_model.pt" ] || { echo "ERROR: no finished $EXP5 run"; exit 1; }
OUT=$HOME/urbanflow_demo_export/bengaluru_2025-10-21_to_23_v5
cd $W5; export URBANFLOW_REPO=$W5 DATA_ROOT=$W5/data
echo "=== (a) 2025 test ($RUN_DIR)"
if [ ! -f "$RUN_DIR/lead_eval.json" ]; then
  $PY tools/evaluate_lead_run.py --run_dir "$RUN_DIR" --data_dir $W5/data --out "$RUN_DIR/lead_eval.json" 2>&1 \
    | grep -v -i warn | tee $W5/score_v5.log
fi
[ -f "$RUN_DIR/lead_eval.json" ] || { echo "ERROR: scoring failed - send me $W5/score_v5.log"; exit 1; }
echo; echo "=== (b) with rain forecast (v5) next to without (v4)"
$PY - "$RUN_DIR/lead_eval.json" $W5/lead_eval_v4.json <<'PYEOF'
import json, sys
v5, v4 = (json.load(open(p)) for p in sys.argv[1:3])
for k, t in (("all", "all hex-hours"), ("new_floods", "new floods only")):
    for m in ("gnn", "gbdt"):
        a, b = v4[k][m], v5[k][m]
        print(f"{t:16s} {m:5s} F1 {a['f1']:.3f} -> {b['f1']:.3f}   PR-AUC {a['pr_auc']:.3f} -> {b['pr_auc']:.3f}")
PYEOF
echo; echo "=== (c) exporting the storm replay"
test -e $OUT && { echo "$OUT already exists, not exporting again"; exit 0; }
$PY tools/export_demo_scenario.py --run_dir "$RUN_DIR" --data_dir $W5/data --out_dir $OUT \
  --start_utc 2025-10-21T14:30 --end_utc 2025-10-23T02:30 --mc_samples 20 2>&1 | grep -v -i warn
