#!/bin/bash
# CB2: the execution-residual arm EX (= EV0 + agent.prior_exec_residual), paired with EV0 per seed; after chain7
CB=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/CB
R=/workspace/camlive/runs/cam_live/cb/ev
while pgrep -f "^/bin/bash ./chain7.sh" >/dev/null; do sleep 20; done
cd /workspace/camlive
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock PYTHONPATH=$CB/snapEX/cam_live/src CAM_LIVE_HOME=$CB/home OMP_NUM_THREADS=4 CAM_LIVE_EVAL_COMMIT="5b918470"
run() { echo "$(date -u +%H:%M:%S) start $*" >> $R/chain.log; nice -n 10 .venv/bin/python -m cam_live.eval.competence run "$@" >> $R/chain.log 2>&1; echo "$(date -u +%H:%M:%S) end rc=$? $*" >> $R/chain.log; }
for seed in 0 1 2; do
  M=$((7 + seed))
  run --arm Bp --arm-name EX --seed $seed --set agent.proposer_resources=true --set agent.prior_exec_residual=true --plan "MECH:$M,PLANDOC:staging" --decisions 8 --plan-decisions 20 --objective-s 520 --hold-s 830 --root $R --out $R/EX_s${seed}.json --no-save
done
echo "$(date -u +%H:%M:%S) chain8 done" >> $R/chain.log
