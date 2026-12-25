#!/bin/bash
# Step 7: same model, labels and settings as gatv2_lead3_v4, plus the recorded rain of the 3 forecast hours
# as input (--future_rain = a PERFECT rain forecast). Own workspace, own run folder; v4 is untouched.
# Reuses the v4 tensor cache (no rebuild). Runs in background, about 10-13 h.
source "$HOME/urbanflow_fix/common.sh"
W5=$HOME/urbanflow_train_v5; EXP5=gatv2_lead3_rain_v5
[ "$(readlink $W5/data/hydrologic_components)" = "$V4" ] || { echo "ERROR: $W5/data/hydrologic_components does not point at v4"; exit 1; }
pgrep -f "model_training/train_gnn.py" >/dev/null && { echo "ERROR: a training is already running"; exit 1; }
test -e $W5/train_v5.log && { echo "ERROR: $W5/train_v5.log exists - v5 was started before; ask before re-running"; exit 1; }
FREE_GB=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)
[ "$FREE_GB" -lt 5 ] && { echo "ERROR: only ${FREE_GB} GB free; need >= 5 GB"; exit 1; }
cd $W5
DATA_ROOT=$W5/data PYTHONUNBUFFERED=1 nohup $PY model_training/train_gnn.py \
  --city bengaluru --source openmeteo --config run_configs/gatv2_lead3_v4.yaml --exp_name $EXP5 \
  --use_gat --num_workers 8 --persistent_workers --log_every_batches 25 --progress_mode plain \
  --production --test_years 2025 --lead_hours 3 --depth_input --future_rain --no_resume > $W5/train_v5.log 2>&1 < /dev/null &
echo $! > $W5/train_v5.pid
echo "started training PID $(cat $W5/train_v5.pid) (lead 3 h, water depth + rain for the forecast hours); log: $W5/train_v5.log"
