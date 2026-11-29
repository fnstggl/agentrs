#!/bin/bash
# LA: remainder of the powered B / Cr2 test (snapshot 9), with the adapter-interference control Cr2na (Cr2 with the
# semantic adapters - LoRA and bridge - frozen at base: no slow adapter steps; frequent core / head updates on) on
# world seeds 1 and 2 right after seed 2's pair. One arm at a time. Ends with a C0i marker in chain14.log (chain15).
LA=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/LA
R=$LA/runs7
while pgrep -f "eval.workshop run --arm Cr2 --seed 2" >/dev/null; do sleep 30; done   # Cr2 s2 runs (orphan)
cd /workspace/camlive
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock CAM_LIVE_HOME=$LA/home OMP_NUM_THREADS=4 \
  PYTHONHASHSEED=0 HF_HOME=/workspace/.hf_home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH=$LA/snap9/cam_live/src CAM_LIVE_EVAL_COMMIT=LA-snap9
wait_mem() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$1" ]; do sleep 30; done; }
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/chain14.log; }
run() { log "start $*"; nice -n 10 .venv/bin/python -m cam_live.eval.workshop run "$@" >> $R/chain14.log 2>&1; log "end rc=$? $*"; }
CQ="--set consequence.enabled=true --set consequence.exec_source=true --set consequence.record_cut=3 --set consequence.refresh_steps=4 --set consequence.refresh_lr=0.001 --set consequence.refresh_retain=0.5"
L2="--set agent.selection_rule=calibrated_residual --set la.interactions=true"
NA="--set optim.adapter_every=1000000000 --set agent.keep_prompts=true"
C() { echo "--seed $1 --world-seed $1 --objectives 6 --decisions 15 --audit-every 1 --cooldown-s 150 --root $R --lease-hold-s 840 $CQ"; }
wait_mem 12000; run --arm Cr2na $(C 1) --out $R/Cr2na_s1.json $L2 $NA
# (Cr2na seed 2 dropped: EU measured the drift - not learning)
for s in 3 4 5; do
  wait_mem 12000; run --arm B $(C $s) --out $R/B_s$s.json
  wait_mem 12000; run --arm Cr2 $(C $s) --out $R/Cr2_s$s.json $L2
done
wait_mem 12000; run --arm C0i $(C 0) --out $R/C0i_s0.json $L2 --set agent.learning=false
log "chain16 done"
