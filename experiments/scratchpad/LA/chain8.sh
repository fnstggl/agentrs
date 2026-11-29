#!/bin/bash
# LA demonstration 5: in-run head learning (EU's per-decision refresh) - fresh head (Cr) vs experienced v2 (Cxr), seed 0
LA=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/LA
SNAP=$LA/snap6
R=$LA/runs6
cd /workspace/camlive
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock PYTHONPATH=$SNAP/cam_live/src \
  CAM_LIVE_HOME=$LA/home OMP_NUM_THREADS=4 PYTHONHASHSEED=0 HF_HOME=/workspace/.hf_home \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CAM_LIVE_EVAL_COMMIT=LA-snap6
wait_mem() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$1" ]; do sleep 30; done; }
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/chain8.log; }
run() { log "start $*"; nice -n 10 .venv/bin/python -m cam_live.eval.workshop run "$@" >> $R/chain8.log 2>&1; log "end rc=$? $*"; }
CQ="--set consequence.enabled=true --set consequence.exec_source=true --set consequence.record_cut=3"
RF="--set consequence.refresh_steps=4 --set consequence.refresh_lr=0.001"
LAR="--set agent.selection_rule=calibrated_residual"
CK2=/workspace/camlive/runs/cam_live/eu/experienced/ckpt_00000095
for s in ${SEEDS:-0}; do
  COMMON="--seed $s --world-seed $s --objectives 6 --decisions 15 --audit-every 5 --cooldown-s 150 --root $R --lease-hold-s 840 $CQ"
  wait_mem 12000; run --arm Cxr $COMMON --out $R/Cxr_s$s.json $LAR $RF --init-from $CK2 --init-mode weights
  wait_mem 12000; run --arm Cr $COMMON --out $R/Cr_s$s.json $LAR $RF
done
log "chain8 done"
