#!/bin/bash
# usage: dni/teams/A/launch.sh <cpu 48|49> <logname> <run.py args...>   (from the research root)
cpu=$1; name=$2; shift 2
case "$cpu" in 48|49) ;; *) echo "team A may only use CPUs 48-49"; exit 1;; esac
cd /workspace/agentrs-wt-clr/research/continual_learning || exit 1
PYTHONPATH=src:. nohup taskset -c "$cpu" /workspace/venvs/clr/bin/python dni/teams/A/run.py "$@" > "dni/teams/A/logs/$name.log" 2>&1 &
pid=$!
echo "$pid $name cpu$cpu $(date -u +%H:%M:%S)" >> dni/teams/A/logs/PIDS.txt
echo "$pid"
