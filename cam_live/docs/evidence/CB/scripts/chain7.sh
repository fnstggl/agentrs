#!/bin/bash
# CB2: outcome evidence off (EV0) vs on (EV1), paired per seed (same seed, same agent.id_salt), seeds 0-2;
# MECH:(7+seed) and the staging planning task with the content stand-in (PLANDOC); one hold per arm and seed.
CB=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/CB
R=/workspace/camlive/runs/cam_live/cb/ev
cd /workspace/camlive
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock PYTHONPATH=$CB/snapEV/cam_live/src CAM_LIVE_HOME=$CB/home OMP_NUM_THREADS=4 CAM_LIVE_EVAL_COMMIT="2ec236c1"
run() { echo "$(date -u +%H:%M:%S) start $*" >> $R/chain.log; nice -n 10 .venv/bin/python -m cam_live.eval.competence run "$@" >> $R/chain.log 2>&1; echo "$(date -u +%H:%M:%S) end rc=$? $*" >> $R/chain.log; }
for seed in 0 1 2; do
  M=$((7 + seed))
  for arm in EV0 EV1; do
    EVSET=""; [ $arm = EV1 ] && EVSET="--set agent.proposer_evidence_chars=1500"
    run --arm Bp --arm-name $arm --seed $seed --set agent.proposer_resources=true $EVSET --plan "MECH:$M,PLANDOC:staging" --decisions 8 --plan-decisions 20 --objective-s 520 --hold-s 830 --root $R --out $R/${arm}_s${seed}.json --no-save
  done
done
echo "$(date -u +%H:%M:%S) chain7 done" >> $R/chain.log
