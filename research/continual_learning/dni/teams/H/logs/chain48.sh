#!/bin/bash
cd /workspace/agentrs-wt-clr/research/continual_learning
for s in 0 1 2; do
  taskset -c 48 /workspace/venvs/clr/bin/python dni/teams/H/sel_clip.py $s > dni/teams/H/logs/w2_clip_s$s.log 2>&1
done
