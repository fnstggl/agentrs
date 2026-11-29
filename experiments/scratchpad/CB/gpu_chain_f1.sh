#!/bin/bash
# CB GPU chain: one process per hold (each takes the shared GPU lock itself, <= 820 s per hold).
set -u
CB=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/CB
R=/workspace/camlive/runs/cam_live/cb/gpu
mkdir -p $R
cd /workspace/camlive
export PYTHONPATH=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/CB/snapF1/cam_live/src
export CAM_LIVE_HOME=$CB/home OMP_NUM_THREADS=4 CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock
export CAM_LIVE_EVAL_COMMIT=${CAM_LIVE_EVAL_COMMIT:-worktree}
PY=.venv/bin/python
C1="SW:rle,MECH:7,CU:record_item"
C2="PLAN:staging"
run() { echo "$(date -u +%H:%M:%S) start $*" >> $R/chain.log; nice -n 10 $PY -m cam_live.eval.competence run "$@" >> $R/chain.log 2>&1; echo "$(date -u +%H:%M:%S) end rc=$? $*" >> $R/chain.log; }
for step in "$@"; do
  case $step in
    A)    run --arm A  --plan "$C1,$C2" --decisions 10 --plan-decisions 20 --root $R --out $R/A.json ;;
    A2)   run --arm A  --plan "$C2" --plan-decisions 20 --root $R --out $R/A.json --resume ;;
    Bp1)  run --arm Bp --plan "$C1" --decisions 10 --root $R --out $R/Bp.json ;;
    Bp2)  run --arm Bp --plan "$C2" --plan-decisions 20 --root $R --out $R/Bp.json --resume ;;
    B1)   run --arm B  --plan "$C1" --decisions 10 --root $R --out $R/B.json ;;
    B2)   run --arm B  --plan "$C2" --plan-decisions 20 --root $R --out $R/B.json --resume ;;
    C1)   run --arm B  --plan "$C1" --decisions 10 --root $R --out $R/BC.json --continue-from $R/B_s0 ;;
    C2)   run --arm B  --plan "$C2" --plan-decisions 20 --root $R --out $R/BC.json --continue-from $R/B_s0 --resume ;;
    Cp1)  run --arm Bp --plan "$C1" --decisions 10 --root $R --out $R/BpC.json --continue-from $R/Bp_s0 ;;
    Cp2)  run --arm Bp --plan "$C2" --plan-decisions 20 --root $R --out $R/BpC.json --continue-from $R/Bp_s0 --resume ;;
    SUST) run --arm Bp --plan "PLAN:staging" --plan-decisions 40 --objective-s 760 --root $R/sustained --out $R/sustained.json ;;
    SUSTC) run --arm Bp --plan "PLAN:staging" --plan-decisions 40 --objective-s 760 --root $R --out $R/BpC_sustained.json --continue-from $R/Bp_s0 --tag S ;;
    GPUTEST) echo "$(date -u +%H:%M:%S) start priorcheck" >> $R/chain.log; nice -n 10 $PY $CB/prior_check.py $R/prior_check.json >> $R/chain.log 2>&1; echo "$(date -u +%H:%M:%S) end priorcheck rc=$?" >> $R/chain.log ;;
  esac
done
echo "$(date -u +%H:%M:%S) chain done" >> $R/chain.log
