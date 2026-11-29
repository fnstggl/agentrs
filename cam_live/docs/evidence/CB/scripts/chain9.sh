#!/bin/bash
# CB3: generator thinking mode (EV1-T, think budget CB3_THINK_TOKENS) vs EV1, paired seeds 0 and 1; unmodified
# archive of 2f55078 + run-time monkeypatching (docs/evidence/CB/scripts/thinking_arm.py); holds <= ~15 min
CB=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/CB
R=/workspace/camlive/runs/cam_live/cb/think
S=/workspace/camlive/cam_live/docs/evidence/CB/scripts/thinking_arm.py
cd /workspace/camlive
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock PYTHONPATH=$CB/snapCB3/cam_live/src CAM_LIVE_HOME=$CB/home OMP_NUM_THREADS=4 CAM_LIVE_EVAL_COMMIT="2f55078(archive)+thinking_arm" CB3_THINK_TOKENS=768
COMMON="--arm Bp --set agent.proposer_resources=true --set agent.proposer_evidence_chars=1500 --decisions 8 --plan-decisions 20 --hold-s 880 --root $R"
run() { echo "$(date -u +%H:%M:%S) start $*" >> $R/chain.log; nice -n 10 .venv/bin/python $S run "$@" >> $R/chain.log 2>&1; echo "$(date -u +%H:%M:%S) end rc=$? $*" >> $R/chain.log; }
for step in "$@"; do
  seed=${step: -1}; M=$((7 + seed))
  case ${step%?} in
    TM) run $COMMON --arm-name EV1-T --seed $seed --plan "MECH:$M" --objective-s 780 --out $R/EV1-T_s$seed.json ;;
    TP) run $COMMON --arm-name EV1-T --seed $seed --plan "PLANDOC:staging" --objective-s 790 --out $R/EV1-T_s$seed.json --resume ;;
    E)  run $COMMON --arm-name EV1 --seed $seed --plan "MECH:$M,PLANDOC:staging" --objective-s 520 --out $R/EV1_s$seed.json --no-save ;;
  esac
done
echo "$(date -u +%H:%M:%S) chain9 done" >> $R/chain.log
