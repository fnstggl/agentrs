#!/bin/bash
# (2) Bp with proposal learning ON vs OFF, paired (same seed / id salt, unbounded learning budget), then (3) C': each
# continued over the same objectives. One process per hold; the live attempt has GPU priority.
CB=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/CB
R=/workspace/camlive/runs/cam_live/cb/pl
cd /workspace/camlive
while pgrep -f "^\.venv/bin/python -m cam_live\.eval\.competence run --arm Bp --arm-name BpNL" >/dev/null; do sleep 15; done
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock PYTHONPATH=$CB/snapPL/cam_live/src CAM_LIVE_HOME=$CB/home OMP_NUM_THREADS=4 CAM_LIVE_EVAL_COMMIT="dc4a3481"
COMMON="--seed 0 --learn-budget-s 1e9 --hold-s 820 --set agent.proposer_resources=true --set optim.adapter_every=2"
C1="SW:merge,MECH:7"
C2="PLANWEB:staging"
SLOW="--set credit.learner.slow_batch_size=8"
run() { echo "$(date -u +%H:%M:%S) start $*" >> $R/chain.log; nice -n 10 .venv/bin/python -m cam_live.eval.competence run "$@" >> $R/chain.log 2>&1; echo "$(date -u +%H:%M:%S) end rc=$? $*" >> $R/chain.log; }
for step in "$@"; do
  case $step in
    PL1) run --arm Bp --arm-name BpPL $COMMON --set agent.proposal_learning=true --plan "$C1" --decisions 10 --objective-s 380 --root $R --out $R/BpPL.json ;;
    NL1) run --arm Bp --arm-name BpNL $COMMON --plan "$C1" --decisions 10 --objective-s 380 --root $R --out $R/BpNL.json ;;
    PL2) run --arm Bp --arm-name BpPL $COMMON --set agent.proposal_learning=true $SLOW --plan "$C2" --plan-decisions 24 --objective-s 700 --root $R --out $R/BpPL.json --resume ;;
    NL2) run --arm Bp --arm-name BpNL $COMMON $SLOW --plan "$C2" --plan-decisions 24 --objective-s 700 --root $R --out $R/BpNL.json --resume ;;
    PL1c) run --arm Bp --arm-name BpPL $COMMON --set agent.proposal_learning=true $SLOW --plan "$C1" --decisions 10 --objective-s 380 --root $R --out $R/BpPL_C.json --continue-from $R/BpPL_s0 ;;
    NL1c) run --arm Bp --arm-name BpNL $COMMON $SLOW --plan "$C1" --decisions 10 --objective-s 380 --root $R --out $R/BpNL_C.json --continue-from $R/BpNL_s0 ;;
    PL2c) run --arm Bp --arm-name BpPL $COMMON --set agent.proposal_learning=true $SLOW --plan "$C2" --plan-decisions 24 --objective-s 700 --root $R --out $R/BpPL_C.json --continue-from $R/BpPL_s0 --resume ;;
    NL2c) run --arm Bp --arm-name BpNL $COMMON $SLOW --plan "$C2" --plan-decisions 24 --objective-s 700 --root $R --out $R/BpNL_C.json --continue-from $R/BpNL_s0 --resume ;;
  esac
done
echo "$(date -u +%H:%M:%S) chain6 done" >> $R/chain.log
