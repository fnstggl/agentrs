#!/bin/bash
# LA demonstration (final design): paired arms on the workshop with rate limits, 6 objectives x 15 decisions.
#   Cxr  experienced consequence head (EU ckpt_00000095, weights only) + EU's in-run head refresh, rule calibrated_residual
#   B    existing globally gated rule (backbone_prior)
#   Cr   fresh head + in-run refresh, calibrated_residual
#   Cx0  experienced head, learning off (acquired knowledge only)
#   C0   fresh head, learning off (count-level knowledge in the calibration state only)
#   Dxr  Cxr + the explicit experimental policy (10 %)
LA=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/LA
SNAP=$LA/snap7
R=$LA/runs7
mkdir -p $R
cd /workspace/camlive
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock PYTHONPATH=$SNAP/cam_live/src \
  CAM_LIVE_HOME=$LA/home OMP_NUM_THREADS=4 PYTHONHASHSEED=0 HF_HOME=/workspace/.hf_home \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CAM_LIVE_EVAL_COMMIT=LA-snap7
wait_mem() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$1" ]; do sleep 30; done; }
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/chain11.log; }
run() { log "start $*"; nice -n 10 .venv/bin/python -m cam_live.eval.workshop run "$@" >> $R/chain11.log 2>&1; log "end rc=$? $*"; }
CQ="--set consequence.enabled=true --set consequence.exec_source=true --set consequence.record_cut=3 --set consequence.refresh_steps=4 --set consequence.refresh_lr=0.001 --set consequence.refresh_retain=0.5"
LAR="--set agent.selection_rule=calibrated_residual"
CK=/workspace/camlive/runs/cam_live/eu/experienced/ckpt_00000095
X="--init-from $CK --init-mode weights"
W=/workspace/camlive/runs/cam_live/eu/experienced/ckpt_00000096
XW="--init-from $W --init-mode weights"
for s in ${SEEDS:-0}; do
  COMMON="--seed $s --world-seed $s --objectives 6 --decisions 15 --audit-every 5 --cooldown-s 150 --root $R --lease-hold-s 840 $CQ"
  wait_mem 12000; run --arm Cwr $COMMON --out $R/Cwr_s$s.json $LAR $XW
  wait_mem 12000; run --arm Cr $COMMON --out $R/Cr_s$s.json $LAR
  wait_mem 12000; run --arm C0 $COMMON --out $R/C0_s$s.json $LAR --set agent.learning=false
  wait_mem 12000; run --arm Cw0 $COMMON --out $R/Cw0_s$s.json $LAR $XW --set agent.learning=false
  wait_mem 12000; run --arm Cx0 $COMMON --out $R/Cx0_s$s.json $LAR $X --set agent.learning=false
  wait_mem 12000; run --arm Dxr $COMMON --out $R/Dxr_s$s.json $LAR $X --set la.experiments=true --set la.exp_rate=0.1
done
log "chain11 done"
