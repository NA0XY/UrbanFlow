#!/bin/bash
# Step 5 (Phase 1b): retrain (base GATv2 -> physics stage) on the v4 labels, forecasting LEAD=3 hours ahead
# with the simulated water depth as an extra input. 2025 is held out (--test_years 2025): trained on
# 2004-2023, epochs/thresholds picked on 2024. Rebuilds the shared tensor cache in .cache/training/bengaluru
# (approved; the cache format changed: it now also stores water depth). Runs in background.
source "$(dirname "$0")/common.sh"
test -f $FIX/step4_passed_v4 || { echo "ERROR: step4_check.sh has not passed (v4 labels)"; exit 1; }
[ "$(readlink $R/local_stage/data_v2/hydrologic_components)" = "$V4" ] || { echo "ERROR: data_v2/hydrologic_components does not point at v4"; exit 1; }
pgrep -f "train_gnn.py.*$EXP" >/dev/null && { echo "ERROR: a $EXP training is already running"; exit 1; }
test -e $W/train_v4.log && { echo "ERROR: $W/train_v4.log exists - a v4 run was started before; ask before re-running"; exit 1; }
FREE_GB=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)
[ "$FREE_GB" -lt 10 ] && { echo "ERROR: only ${FREE_GB} GB free; the cache grows by ~6 GB, need >= 10 GB"; exit 1; }
cd $W
RUNCFG=local_stage/run_configs/${EXP}.yaml
$PY - <<PYEOF
import yaml
c = yaml.safe_load(open("local_stage/run_configs/gatv2_fixedlabels_v3.yaml"))
h = yaml.safe_load(open("$FIX/config.yaml"))["hydrology"]
c["hydrology"].update({k: h[k] for k in ("municipal_drain_rate_mm", "decay_lambda", "route_substeps",
                                          "calibrated_flood_mm", "target_label", "calibration_note",
                                          "fill_pits", "lake_file", "lake_min_fraction") if k in h})
yaml.safe_dump(c, open("$RUNCFG", "w"), sort_keys=False)
print("run config:", "$RUNCFG", c["hydrology"])
PYEOF
DATA_ROOT=$W/data PYTHONUNBUFFERED=1 nohup $PY model_training/train_gnn.py \
  --city bengaluru --source openmeteo \
  --config $RUNCFG --exp_name $EXP \
  --use_gat --num_workers 8 --persistent_workers --log_every_batches 25 --progress_mode plain \
  --production --test_years 2025 --lead_hours $LEAD --depth_input --no_resume > $W/train_v4.log 2>&1 < /dev/null &
echo $! > $W/train_v4.pid
echo "started training PID $(cat $W/train_v4.pid) (lead $LEAD h, water-depth input); log: $W/train_v4.log (cache rebuild ~1 h, then ~45 min/epoch)"
