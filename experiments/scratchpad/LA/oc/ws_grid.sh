#!/bin/bash
LA=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/LA
cd /workspace/camlive
for run in B_s0 B_s1 B_s2 Cr2_s0 Cr2_s1 Cwr2_s0 Cwh_s0 Cxr_s0 Cwr_s0; do
  w=${run##*_s}; case $run in Cwh*|Cwr*|Cxr*) w=0;; esac
  for v in "flat 1 1" "classes 1 1" "generated 2 1" "flat 1 0" "classes 1 0" "generated 2 0" "generated 2 0.5" "generated 1 0" "generated 4 0"; do
    set -- $v
    out=$(PYTHONPATH=cam_live/src OMP_NUM_THREADS=1 .venv/bin/python cam_live/tools/la_replay_rule.py $LA/runs7/$run $w 150 prior_pool='"'$1'"' prior_strength=$2 follow_temperature=$3 2>&1 | head -1)
    echo "$run $1 m=$2 t=$3 :: $out"
  done &
done
wait
