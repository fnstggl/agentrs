#!/bin/bash
# N5 replication: both final arms on worlds 0-15 with a new sampling seed (11); beta fixed at 30 (selected before).
set -uo pipefail
CAM_NUM_HOME=/workspace/cam-num; REPO=/workspace/cam-numerical
S="$REPO/cam_numerical/scripts"; E="$CAM_NUM_HOME/experiments/n5"; L="$CAM_NUM_HOME/logs"
for b in 0 30; do
  out="$E/final_w0-15_beta${b}_s11"
  [ -f "$out/eval_summary.jsonl" ] && continue
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$S/run_isolated.sh" ornith "$S/ornith_servicelab.py" --mode eval \
    --worlds 0-15 --critic "$E/critic_full/critic.pt" --beta "$b" --features all --seed 11 --out "$out" \
    > "$L/n5_$(basename "$out").log" 2>&1
done
echo replication-done >> "$L/n5_select.log"
