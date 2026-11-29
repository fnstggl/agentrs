#!/bin/bash
LA=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/LA
cd /workspace/camlive
for run in runs7/B_s0 runs7/B_s1 runs7/B_s2 runs7/Cr2_s0 runs7/Cr2_s1 runs7/Cr2_s2 runs7/Cwr2_s0 runs7/Cwh_s0 runs7/Cxr_s0 runs7/Cwr_s0 runs10/Cr2o_s0 runs10/B_s0 runs10/Cr2_s0; do
  w=${run##*_s}
  for v in "candidate 0.5" "class 0.5" "class_split 0.5" "class 0.25" "candidate 0.25"; do
    set -- $v
    out=$(PYTHONPATH=cam_live/src OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python cam_live/tools/la_replay_rule.py $LA/$run $w 150 sharpen_level='"'$1'"' follow_temperature=$2 2>&1 | head -2 | tr '\n' ' ')
    echo "$run|$1 t=$2|$out"
  done &
done
wait
