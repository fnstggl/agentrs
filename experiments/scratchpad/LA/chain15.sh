#!/bin/bash
# LA: experienced vs fresh, paired at decision 0 (snapshot 10 includes e897c107: environment tool order), world 0,
# then world 1 (unseen mechanics) if time remains. Starts after chain14's C0i; stops chain14 before its old-snapshot
# Cwr2 on world 1. One arm at a time.
LA=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/LA
R=$LA/runs10
mkdir -p $R
until grep -q "end rc=.*--arm C0i" $LA/runs7/chain14.log 2>/dev/null; do sleep 60; done
while pgrep -f "eval.workshop run --arm C0i" >/dev/null; do sleep 30; done
cd /workspace/camlive
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock CAM_LIVE_HOME=$LA/home OMP_NUM_THREADS=4 \
  PYTHONHASHSEED=0 HF_HOME=/workspace/.hf_home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH=$LA/snap10/cam_live/src CAM_LIVE_EVAL_COMMIT=LA-snap10
wait_mem() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$1" ]; do sleep 30; done; }
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/chain15.log; }
run() { log "start $*"; nice -n 10 .venv/bin/python -m cam_live.eval.workshop run "$@" >> $R/chain15.log 2>&1; log "end rc=$? $*"; }
CQ="--set consequence.enabled=true --set consequence.exec_source=true --set consequence.record_cut=3 --set consequence.refresh_steps=4 --set consequence.refresh_lr=0.001 --set consequence.refresh_retain=0.5"
L2="--set agent.selection_rule=calibrated_residual --set la.interactions=true"
W=/workspace/camlive/runs/cam_live/eu/experienced/ckpt_00000096
C() { echo "--seed $1 --world-seed $1 --objectives 6 --decisions 15 --audit-every 1 --cooldown-s 150 --root $R --lease-hold-s 840 $CQ"; }
PC() { .venv/bin/python -c "import json,sys; from cam_live.eval.competence import pair_check; print(json.dumps(pair_check(sys.argv[1:], inputs_only=True), default=str)[:3000])" "$@"; }
# world 0: experienced vs fresh, paired at decision 0
wait_mem 12000; run --arm B $(C 0) --out $R/B_s0.json
wait_mem 12000; run --arm Cr2 $(C 0) --out $R/Cr2_s0.json $L2
wait_mem 12000; run --arm Cwr2 $(C 0) --out $R/Cwr2_s0.json $L2 --init-from $W --init-mode weights
wait_mem 12000; run --arm Cwh $(C 0) --out $R/Cwh_s0.json $L2 --init-from $W --init-mode weights --init-fresh-groups semantic_adapters
wait_mem 12000; run --arm Cr2g $(C 0) --out $R/Cr2g_s0.json $L2 --set la.digest=true
PC $R/B_s0.json $R/Cr2_s0.json $R/Cwr2_s0.json $R/Cwh_s0.json $R/Cr2g_s0.json > $R/pair_check_s0.json 2>&1
# world 1 (unseen mechanics): relevance transfer on vs off (source: this world-0 Cr2's validated relevance), B, Cwr2
wait_mem 12000; run --arm Cr2 $(C 1) --out $R/Cr2_s1.json $L2
wait_mem 12000; run --arm Cr2t $(C 1) --out $R/Cr2t_s1.json $L2 --set la.relevance_transfer=true --la-transfer-from $R/Cr2_s0/la_state.json
PC $R/Cr2_s1.json $R/Cr2t_s1.json > $R/pair_check_s1.json 2>&1
wait_mem 12000; run --arm B $(C 1) --out $R/B_s1.json
wait_mem 12000; run --arm Cwr2 $(C 1) --out $R/Cwr2_s1.json $L2 --init-from $W --init-mode weights
PC $R/B_s1.json $R/Cr2_s1.json $R/Cr2t_s1.json $R/Cwr2_s1.json >> $R/pair_check_s1.json 2>&1
log "chain15 done"
