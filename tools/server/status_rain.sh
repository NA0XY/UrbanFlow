#!/bin/bash
# Status of steps 7 and 8 (rain-forecast retrain). Safe to run any time.
W5=$HOME/urbanflow_train_v5
echo "=== 7. training ($W5/train_v5.log)"
if [ -f $W5/train_v5.pid ] && kill -0 $(cat $W5/train_v5.pid) 2>/dev/null; then echo "RUNNING (PID $(cat $W5/train_v5.pid))"
elif [ -f $W5/train_v5.log ]; then echo "not running (finished or crashed)"; else echo "not started"; fi
if [ -f $W5/train_v5.log ]; then
  grep -E "Epoch [0-9]+/[0-9]+ done|\[phys:|best_model.pt =|Training for .* complete|Traceback|Error" $W5/train_v5.log | cut -c1-200 | tail -6
  echo "--- last line:"; tail -c 300 $W5/train_v5.log | tr '\r' '\n' | tail -1
fi
echo "=== 8. scoring"
[ -f $W5/score_v5.log ] && sed -n '/^ALL HEX-HOURS, TEST/,$p' $W5/score_v5.log || echo "not done"
echo "=== GPU / disk"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
df -h ~ | tail -1
