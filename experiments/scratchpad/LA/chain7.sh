#!/bin/bash
# LA demonstration 4: C with the experienced consequence head (EU's checkpoint, weights only) vs chain6's fresh C,
# and the same with learning off (acquired knowledge vs in-run learning). Usage: CKPT=<path> chain7.sh
LA=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/LA
SNAP=$LA/snap6
R=$LA/runs6
cd /workspace/camlive
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock PYTHONPATH=$SNAP/cam_live/src \
  CAM_LIVE_HOME=$LA/home OMP_NUM_THREADS=4 PYTHONHASHSEED=0 HF_HOME=/workspace/.hf_home \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CAM_LIVE_EVAL_COMMIT=LA-snap6
wait_mem() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$1" ]; do sleep 30; done; }
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/chain7.log; }
run() { log "start $*"; nice -n 10 .venv/bin/python -m cam_live.eval.workshop run "$@" >> $R/chain7.log 2>&1; log "end rc=$? $*"; }
CQ="--set consequence.enabled=true --set consequence.exec_source=true --set consequence.record_cut=3"
LAR="--set agent.selection_rule=calibrated_residual"
for s in ${SEEDS:-0 1}; do
  COMMON="--seed $s --world-seed $s --objectives 6 --decisions 15 --audit-every 5 --cooldown-s 150 --root $R --lease-hold-s 840 $CQ"
  wait_mem 12000; run --arm Cx $COMMON --out $R/Cx_s$s.json $LAR --init-from $CKPT --init-mode weights
  wait_mem 12000; run --arm Cx0 $COMMON --out $R/Cx0_s$s.json $LAR --init-from $CKPT --init-mode weights --set agent.learning=false
done
log "chain7 done"
