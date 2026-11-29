#!/bin/bash
# LA chain19 = chain18 with --save on EU's guard pair (EU scores their final adapters); chain18 = chain17 continued (its Cwr2 s0 arm runs on as an orphan), with EU's slow-guard pair (EU 194ed57a,
# snapshot 11 = HEAD 931ef838) inserted after the world-0 block: Cr2sl (credit.learner.slow_guard_rule legacy) vs
# Cr2sc (calibrated), world 0 / seed 0, paired at decision 0.
# chain17 (coordinator, 12:30): chain15b's world-0 block first, on snapshot 10b (snapshot 10 + d09300d8's trust.py: the
# deployed default pi0 of calibrated_residual), then B / Cr2 seeds 3-5 on snapshot 9 as time allows, C0i last.
# Cr2na s1 dropped; world 1 of chain15b (transfer pair) not scheduled. One arm at a time; no arm starts after 21:40 UTC.
LA=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/LA
cd /workspace/camlive
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock CAM_LIVE_HOME=$LA/home OMP_NUM_THREADS=4 \
  PYTHONHASHSEED=0 HF_HOME=/workspace/.hf_home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wait_mem() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$1" ]; do sleep 30; done; }
late() { [ "$(date -u +%H%M)" -ge 2140 ]; }
log() { echo "$(date -u +%H:%M:%S) $*" >> $LOG; }
run() { if late; then log "skip (after 21:40) $*"; return; fi; wait_mem 12000; log "start $*"
        nice -n 10 .venv/bin/python -m cam_live.eval.workshop run "$@" >> $LOG 2>&1; log "end rc=$? $*"; }
CQ="--set consequence.enabled=true --set consequence.exec_source=true --set consequence.record_cut=3 --set consequence.refresh_steps=4 --set consequence.refresh_lr=0.001 --set consequence.refresh_retain=0.5"
L2="--set agent.selection_rule=calibrated_residual --set la.interactions=true"
PC() { .venv/bin/python -c "import json,sys; from cam_live.eval.competence import pair_check; print(json.dumps(pair_check(sys.argv[1:], inputs_only=True), default=str)[:3000])" "$@"; }
# ---- world 0 on snapshot 10b
R=$LA/runs10; mkdir -p $R; LOG=$R/chain15.log
export PYTHONPATH=$LA/snap10b/cam_live/src CAM_LIVE_EVAL_COMMIT=LA-snap10b
W=/workspace/camlive/runs/cam_live/eu/experienced/ckpt_00000096
C() { echo "--seed $1 --world-seed $1 --objectives 6 --decisions 15 --audit-every 1 --cooldown-s 150 --root $R --lease-hold-s 840 $CQ"; }
OLD="--set la.prior_pool=flat --set la.follow_temperature=1.0"
while pgrep -f "eval.workshop run --arm Cwr2 --seed 0" >/dev/null; do sleep 30; done
log "end (orphan of chain17) --arm Cwr2 --seed 0 (snapshot 10b, new default)"
run --arm Cwh $(C 0) --out $R/Cwh_s0.json $L2 --init-from $W --init-mode weights --init-fresh-groups semantic_adapters
run --arm Cr2g $(C 0) --out $R/Cr2g_s0.json $L2 --set la.digest=true
PC $R/Cr2o_s0.json $R/B_s0.json $R/Cr2_s0.json $R/Cwr2_s0.json $R/Cwh_s0.json $R/Cr2g_s0.json > $R/pair_check_s0.json 2>&1
log "world-0 block done"
# ---- EU: slow-step guard legacy vs calibrated (snapshot 11), paired at decision 0
export PYTHONPATH=$LA/snap11/cam_live/src CAM_LIVE_EVAL_COMMIT=LA-snap11-931ef838
run --arm Cr2sl $(C 0) --out $R/Cr2sl_s0.json $L2 --set credit.learner.slow_guard_rule=legacy --save
run --arm Cr2sc $(C 0) --out $R/Cr2sc_s0.json $L2 --set credit.learner.slow_guard_rule=calibrated --save
PC $R/Cr2sl_s0.json $R/Cr2sc_s0.json > $R/pair_check_eu_s0.json 2>&1
log "EU slow-guard pair done"
# ---- B / Cr2 seeds 3-5 on snapshot 9 (the powered test), then C0i
R=$LA/runs7; LOG=$R/chain14.log
export PYTHONPATH=$LA/snap9/cam_live/src CAM_LIVE_EVAL_COMMIT=LA-snap9
C() { echo "--seed $1 --world-seed $1 --objectives 6 --decisions 15 --audit-every 1 --cooldown-s 150 --root $R --lease-hold-s 840 $CQ"; }
for s in 3 4 5; do
  run --arm B $(C $s) --out $R/B_s$s.json
  run --arm Cr2 $(C $s) --out $R/Cr2_s$s.json $L2
done
run --arm C0i $(C 0) --out $R/C0i_s0.json $L2 --set agent.learning=false
log "chain19 done"
