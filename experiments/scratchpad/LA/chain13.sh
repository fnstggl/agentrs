#!/bin/bash
# LA: the remaining seed-0 arms, strictly one at a time (one resident model), started only after BB's GPU window.
LA=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/LA
R=$LA/runs7
cd /workspace/camlive
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock CAM_LIVE_HOME=$LA/home OMP_NUM_THREADS=4 \
  PYTHONHASHSEED=0 HF_HOME=/workspace/.hf_home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wait_mem() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$1" ]; do sleep 30; done; }
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/chain13.log; }
run() { log "start $*"; nice -n 10 .venv/bin/python -m cam_live.eval.workshop run "$@" >> $R/chain13.log 2>&1; log "end rc=$? $*"; }
CQ="--set consequence.enabled=true --set consequence.exec_source=true --set consequence.record_cut=3 --set consequence.refresh_steps=4 --set consequence.refresh_lr=0.001 --set consequence.refresh_retain=0.5"
LAR="--set agent.selection_rule=calibrated_residual"
XW="--init-from /workspace/camlive/runs/cam_live/eu/experienced/ckpt_00000096 --init-mode weights"
X="--init-from /workspace/camlive/runs/cam_live/eu/experienced/ckpt_00000095 --init-mode weights"
s=0
C5="--seed $s --world-seed $s --objectives 6 --decisions 15 --audit-every 5 --cooldown-s 150 --root $R --lease-hold-s 840 $CQ"
C1="--seed $s --world-seed $s --objectives 6 --decisions 15 --audit-every 1 --cooldown-s 150 --root $R --lease-hold-s 840 $CQ"
S7="env PYTHONPATH=$LA/snap7/cam_live/src CAM_LIVE_EVAL_COMMIT=LA-snap7"
S8="env PYTHONPATH=$LA/snap8/cam_live/src CAM_LIVE_EVAL_COMMIT=LA-snap8"
run1() { log "start $*"; "$@" >> $R/chain13.log 2>&1; log "end rc=$? $*"; }
W=".venv/bin/python -m cam_live.eval.workshop run"
wait_mem 12000; run1 $S8 nice -n 10 $W --arm Cwr2 $C1 --out $R/Cwr2_s$s.json $LAR $XW --set la.interactions=true
wait_mem 12000; run1 $S8 nice -n 10 $W --arm Cr2 $C1 --out $R/Cr2_s$s.json $LAR --set la.interactions=true
wait_mem 12000; run1 $S7 nice -n 10 $W --arm Cr $C5 --out $R/Cr_s$s.json $LAR
wait_mem 12000; run1 $S7 nice -n 10 $W --arm C0 $C5 --out $R/C0_s$s.json $LAR --set agent.learning=false
wait_mem 12000; run1 $S7 nice -n 10 $W --arm Cw0 $C5 --out $R/Cw0_s$s.json $LAR $XW --set agent.learning=false
wait_mem 12000; run1 $S7 nice -n 10 $W --arm Cx0 $C5 --out $R/Cx0_s$s.json $LAR $X --set agent.learning=false
wait_mem 12000; run1 $S7 nice -n 10 $W --arm Dxr $C5 --out $R/Dxr_s$s.json $LAR $X --set la.experiments=true --set la.exp_rate=0.1
log "chain13 done"
