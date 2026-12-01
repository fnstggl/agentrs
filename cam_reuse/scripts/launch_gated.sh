#!/bin/bash
# R7: shared cycle 0 (frozen eval + block 0 + c0 candidates), then the arms in parallel on the GPU pool
# (/workspace/cam-reuse/gpu_pool.txt; shared with CAM Live - only GPUs listed there are ever used).
G=/workspace/cam-reuse/experiments/pathA/gated
PY=/workspace/cam-reuse/venvs/cam-reuse/bin/python
cd "$(dirname "$0")/.."
mkdir -p $G
$PY scripts/run_gated_lifetime.py --out $G/shared --arm shared --cycles 1 >> $G/shared.driver.log 2>&1 || exit 1
for spec in "replay_all none replay" "replay_gate val replay" "anchor_all none anchor" "current_all none current"; do
  set -- $spec
  $PY scripts/run_gated_lifetime.py --out $G/$1 --arm $1 --gate $2 --recipe $3 --shared $G/shared --probe \
    >> $G/$1.driver.log 2>&1 &
  sleep 5
done
wait
echo "R7 ALL DONE $(date)" >> $G/shared.driver.log
