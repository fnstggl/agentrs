#!/bin/bash
# run several run.py invocations sequentially on one CPU: seq.sh <cpu> <name> "<args1>" "<args2>" ...
cpu=$1; name=$2; shift 2
case "$cpu" in 48|49) ;; *) echo "team A may only use CPUs 48-49"; exit 1;; esac
cd /workspace/agentrs-wt-clr/research/continual_learning || exit 1
(
for args in "$@"; do
  echo "=== $args"
  eval PYTHONPATH=src:. taskset -c "$cpu" /workspace/venvs/clr/bin/python dni/teams/A/run.py $args
done
) > "dni/teams/A/logs/$name.log" 2>&1 &
pid=$!
echo "$pid $name(seq) cpu$cpu $(date -u +%H:%M:%S)" >> dni/teams/A/logs/PIDS.txt
echo "$pid"
