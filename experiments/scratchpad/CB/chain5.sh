#!/bin/bash
# second round on HEAD (lr_experiential 1e-4, PS's F1): every arm on all four objectives, seed 1, one hold each
CB=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/CB
R=/workspace/camlive/runs/cam_live/cb/gpu
while pgrep -f "^/bin/bash ./chain4.sh" >/dev/null; do sleep 20; done
cd /workspace/camlive
[ -d $CB/snapH ] || { echo "no snapH"; exit 1; }; H=$(cut -d" " -f4 $CB/snapH/SNAPSHOT.txt)
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock PYTHONPATH=$CB/snapH/cam_live/src CAM_LIVE_HOME=$CB/home OMP_NUM_THREADS=4 CAM_LIVE_EVAL_COMMIT="$H"
P="SW:rle,MECH:7,CU:record_item,PLAN:staging"
for arm in Bp B A; do
  echo "$(date -u +%H:%M:%S) start HEAD($H) seed1 $arm" >> $R/chain.log
  nice -n 10 .venv/bin/python -m cam_live.eval.competence run --arm $arm --seed 1 --plan "$P" --decisions 10 --plan-decisions 20 --hold-s 830 --objective-s 330 --root $R/head --out $R/head/${arm}_seed1.json >> $R/chain.log 2>&1
  echo "$(date -u +%H:%M:%S) end HEAD seed1 $arm rc=$?" >> $R/chain.log
done
