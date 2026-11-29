#!/bin/bash
CB=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/CB
while pgrep -f "gpu_chain.sh GPUTEST A Bp1" >/dev/null; do sleep 20; done
CAM_LIVE_EVAL_COMMIT="939be07+competence@ce8be60" $CB/gpu_chain.sh A2 GPUTEST C1
# the sustained staging run: with PS's F1 when it is committed (snapshot of HEAD then), else the same snapshot
cd /workspace/camlive
if git log --format=%s 551ff3b..HEAD -- cam_live/src/cam_live/nn | grep -qi "F1"; then
  H=$(git rev-parse --short HEAD); rm -rf $CB/snapF1 && mkdir -p $CB/snapF1 && git archive HEAD cam_live | tar -x -C $CB/snapF1
  cp $CB/snap/cam_live/src/cam_live/eval/competence.py $CB/snapF1/cam_live/src/cam_live/eval/competence.py
  echo "snapF1 = $H + competence of the run snapshot" > $CB/snapF1/SNAPSHOT.txt
  sed "s#$CB/snap/cam_live/src#$CB/snapF1/cam_live/src#" $CB/gpu_chain.sh > $CB/gpu_chain_f1.sh; chmod +x $CB/gpu_chain_f1.sh
  CAM_LIVE_EVAL_COMMIT="$H(F1)" $CB/gpu_chain_f1.sh SUST
else
  CAM_LIVE_EVAL_COMMIT="939be07+competence@ce8be60" $CB/gpu_chain.sh SUST
fi
CAM_LIVE_EVAL_COMMIT="939be07+competence@ce8be60" $CB/gpu_chain.sh C2
