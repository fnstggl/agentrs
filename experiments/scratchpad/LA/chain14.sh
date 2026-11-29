#!/bin/bash
# LA: the powered realised-competence test, one arm at a time (snapshot 9 = snapshot 8 + AU's GPU offload + runner).
#   Cwh   workshop-experienced head + core, adapters kept at base values (head transfer without adapter interference)
#   B/Cr2 paired over world seeds 1..5 (fresh weights; Cr2 = calibrated_residual + interactions + per-run audits)
#   C0i   Cr2 with learning off (seed 0); Cwr2 on world 1 (unseen mechanics)
LA=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/LA
R=$LA/runs7
cd /workspace/camlive
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock CAM_LIVE_HOME=$LA/home OMP_NUM_THREADS=4 \
  PYTHONHASHSEED=0 HF_HOME=/workspace/.hf_home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH=$LA/snap9/cam_live/src CAM_LIVE_EVAL_COMMIT=LA-snap9
wait_mem() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$1" ]; do sleep 30; done; }
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/chain14.log; }
run() { log "start $*"; nice -n 10 .venv/bin/python -m cam_live.eval.workshop run "$@" >> $R/chain14.log 2>&1; log "end rc=$? $*"; }
CQ="--set consequence.enabled=true --set consequence.exec_source=true --set consequence.record_cut=3 --set consequence.refresh_steps=4 --set consequence.refresh_lr=0.001 --set consequence.refresh_retain=0.5"
L2="--set agent.selection_rule=calibrated_residual --set la.interactions=true"
W=/workspace/camlive/runs/cam_live/eu/experienced/ckpt_00000096
C() { echo "--seed $1 --world-seed $1 --objectives 6 --decisions 15 --audit-every 1 --cooldown-s 150 --root $R --lease-hold-s 840 $CQ"; }
while pgrep -f "eval.workshop run --arm Cr2 --seed 0" >/dev/null; do sleep 30; done   # one resident arm at a time
wait_mem 12000; run --arm Cwh $(C 0) --out $R/Cwh_s0.json $L2 --init-from $W --init-mode weights --init-fresh-groups semantic_adapters
for s in 1 2 3 4 5; do
  wait_mem 12000; run --arm B $(C $s) --out $R/B_s$s.json
  wait_mem 12000; run --arm Cr2 $(C $s) --out $R/Cr2_s$s.json $L2
done
wait_mem 12000; run --arm C0i $(C 0) --out $R/C0i_s0.json $L2 --set agent.learning=false
wait_mem 12000; run --arm Cwr2 $(C 1) --out $R/Cwr2_s1.json $L2 --init-from $W --init-mode weights
log "chain14 done"
