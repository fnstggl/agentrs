#!/bin/bash
CB=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/CB
R=/workspace/camlive/runs/cam_live/cb/gpu
while ps -eo args | grep -q '^\.venv/bin/python -m cam_live\.eval\.competence run'; do sleep 15; done
export CAM_LIVE_EVAL_COMMIT="939be07+prior-crop-fix+competence"
echo "$(date -u +%H:%M:%S) chain4: rerun under a sandbox-traversable root" >> $R/chain.log
$CB/gpu_chain.sh Bp1 B1 A Bp2 B2 C1
cd /workspace/camlive
if git log --format=%s 551ff3b..HEAD -- cam_live/src/cam_live/nn | grep -qi "F1"; then
  H=$(git rev-parse --short HEAD); rm -rf $CB/snapF1 && mkdir -p $CB/snapF1 && git archive HEAD cam_live | tar -x -C $CB/snapF1
  cp $CB/snap/cam_live/src/cam_live/eval/competence.py $CB/snapF1/cam_live/src/cam_live/eval/competence.py
  echo "snapF1 = $H + competence of the run snapshot" > $CB/snapF1/SNAPSHOT.txt
  sed "s#$CB/snap/cam_live/src#$CB/snapF1/cam_live/src#" $CB/gpu_chain.sh > $CB/gpu_chain_f1.sh; chmod +x $CB/gpu_chain_f1.sh
  echo "$(date -u +%H:%M:%S) sustained run with F1 at $H" >> $R/chain.log
  CAM_LIVE_EVAL_COMMIT="$H(F1)" $CB/gpu_chain_f1.sh SUST
else
  echo "$(date -u +%H:%M:%S) sustained run without F1 (not committed)" >> $R/chain.log
  $CB/gpu_chain.sh SUST
fi
$CB/gpu_chain.sh C2
echo "$(date -u +%H:%M:%S) chain3 done" >> $R/chain.log
