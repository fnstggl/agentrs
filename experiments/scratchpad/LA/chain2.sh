#!/bin/bash
# LA probe 2 (calibration map): does the calibrated residual acquire reliability on the workshop with the real model?
LA=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/LA
SNAP=$LA/snap2
R=$LA/runs2
mkdir -p $R
cd /workspace/camlive
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock PYTHONPATH=$SNAP/cam_live/src \
  CAM_LIVE_HOME=$LA/home OMP_NUM_THREADS=4 PYTHONHASHSEED=0 HF_HOME=/workspace/.hf_home \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CAM_LIVE_EVAL_COMMIT=LA-snap2
wait_mem() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$1" ]; do sleep 30; done; }
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/chain.log; }
run() { log "start $*"; nice -n 10 .venv/bin/python -m cam_live.eval.workshop run "$@" >> $R/chain.log 2>&1; log "end rc=$? $*"; }
COMMON="--seed 0 --world-seed 0 --objectives 3 --decisions 12 --audit-every 4 --root $R --lease-hold-s 840"
wait_mem 12000
run --arm C $COMMON --out $R/C_s0.json --set agent.selection_rule=calibrated_residual
wait_mem 12000
run --arm B $COMMON --out $R/B_s0.json
log "chain1 done"
