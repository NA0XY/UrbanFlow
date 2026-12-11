#!/bin/bash
# Step 5: full retrain (base GATv2 -> physics stage) on the checked labels. Runs in background.
# 2025 is held out completely (--test_years 2025): trained on 2004-2023, epochs/thresholds picked on 2024.
# Overwrites the shared tensor cache in .cache/training/bengaluru (approved).
source "$(dirname "$0")/common.sh"
grep -q "LABEL CHECK PASSED" $FIX/check_v3.log 2>/dev/null || { echo "ERROR: run step4_check.sh first (labels must pass)"; exit 1; }
test -f $FIX/step4_passed || { echo "ERROR: step4_check.sh has not passed (labels + plausibility)"; exit 1; }
[ "$(readlink $R/local_stage/data_v2/hydrologic_components)" = "$V3" ] || { echo "ERROR: data_v2/hydrologic_components does not point at v3"; exit 1; }
pgrep -f "train_gnn.py.*$EXP" >/dev/null && { echo "ERROR: a $EXP training is already running"; exit 1; }
cd $W
# run config = previous one with the calibrated hydrology recorded (labels come from the parquet files;
# only time_of_concentration_hours = 12 is used by training)
RUNCFG=local_stage/run_configs/gatv2_surrogate_v3.yaml
$PY - <<PYEOF
import yaml
c = yaml.safe_load(open("local_stage/run_configs/gatv2_fixedlabels_v3.yaml"))
h = yaml.safe_load(open("$FIX/config.yaml"))["hydrology"]
c["hydrology"].update({k: h[k] for k in ("municipal_drain_rate_mm", "decay_lambda", "route_substeps",
                                          "calibrated_flood_mm", "target_label", "calibration_note") if k in h})
yaml.safe_dump(c, open("$RUNCFG", "w"), sort_keys=False)
print("run config:", "$RUNCFG", c["hydrology"])
PYEOF
DATA_ROOT=$W/data PYTHONUNBUFFERED=1 nohup $PY model_training/train_gnn.py \
  --city bengaluru --source openmeteo \
  --config $RUNCFG --exp_name $EXP \
  --use_gat --num_workers 8 --persistent_workers --log_every_batches 25 --progress_mode plain \
  --production --test_years 2025 --no_resume > $W/train_v3.log 2>&1 < /dev/null &
echo $! > $W/train_v3.pid
echo "started training PID $(cat $W/train_v3.pid); log: $W/train_v3.log (cache rebuild ~1 h, then ~45 min/epoch)"
