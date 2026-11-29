#!/bin/bash
# CB3 (continued): the remaining holds use the runtime's own GPU lease (<= 840 s per hold, released and re-acquired
# at decision boundaries in the same process), so a 20-decision thinking objective is not cut by the lease
CB=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/CB
R=/workspace/camlive/runs/cam_live/cb/think
S=/workspace/camlive/cam_live/docs/evidence/CB/scripts/thinking_arm.py
while pgrep -f "thinking_arm.py run --arm Bp" >/dev/null; do sleep 15; done
cd /workspace/camlive
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock PYTHONPATH=$CB/snapCB3/cam_live/src CAM_LIVE_HOME=$CB/home OMP_NUM_THREADS=4 CAM_LIVE_EVAL_COMMIT="2f55078(archive)+thinking_arm" CB3_THINK_TOKENS=768 CB3_LEASE=1 CB3_HOLD_S=840
COMMON="--arm Bp --set agent.proposer_resources=true --set agent.proposer_evidence_chars=1500 --decisions 8 --plan-decisions 20 --hold-s 6000 --no-lock --root $R"
run() { echo "$(date -u +%H:%M:%S) start $*" >> $R/chain.log; nice -n 10 .venv/bin/python $S run "$@" >> $R/chain.log 2>&1; echo "$(date -u +%H:%M:%S) end rc=$? $*" >> $R/chain.log; }
run $COMMON --arm-name EV1-T --seed 0 --plan "PLANDOC:staging" --objective-s 3000 --out $R/EV1-T_s0.json --resume --no-save
run $COMMON --arm-name EV1-T --seed 1 --plan "MECH:8,PLANDOC:staging" --objective-s 3000 --out $R/EV1-T_s1.json --no-save
run $COMMON --arm-name EV1 --seed 0 --plan "MECH:7,PLANDOC:staging" --objective-s 1500 --out $R/EV1_s0.json --no-save
run $COMMON --arm-name EV1 --seed 1 --plan "MECH:8,PLANDOC:staging" --objective-s 1500 --out $R/EV1_s1.json --no-save
echo "$(date -u +%H:%M:%S) chain10 done" >> $R/chain.log
