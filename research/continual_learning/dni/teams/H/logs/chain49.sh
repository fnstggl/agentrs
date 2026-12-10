#!/bin/bash
cd /workspace/agentrs-wt-clr/research/continual_learning
while ps -p 389760 > /dev/null; do sleep 5; done
taskset -c 49 /workspace/venvs/clr/bin/python dni/teams/H/sel_scratch.py 1 > dni/teams/H/logs/w2_scratch_s1.log 2>&1
