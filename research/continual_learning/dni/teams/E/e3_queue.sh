#!/bin/bash
# usage: e3_queue.sh <cpu> <log> <jobfile>; job lines: "<kind> <seed> <part>"
cpu=$1; log=$2; jobs=$3
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd /workspace/agentrs-wt-clr/research/continual_learning
while read -r kind seed part; do
  [ -z "$kind" ] && continue
  case "$kind" in \#*) continue;; esac
  if [ -f "dni/teams/E/res_e3/${kind}_${part}_s${seed}.json" ]; then echo "skip $kind $seed $part"; continue; fi
  taskset -c "$cpu" /workspace/venvs/clr/bin/python dni/teams/E/e3_lab.py "$kind" "$seed" "$part" 2>&1 | grep --line-buffered -v -i warn
done < "$jobs" >> "dni/teams/E/logs/$log" 2>&1
echo "QUEUE DONE $(date)" >> "dni/teams/E/logs/$log"
