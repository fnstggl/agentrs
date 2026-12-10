#!/bin/bash
# usage: queue.sh <cpu> <logname> <cmd-args>...   (each line of a job list: "<kind> <methods> <mems> <seed> [cfg-json]")
# Runs the jobs listed in file $3 sequentially, pinned to CPU $1, single-threaded.
cpu=$1; log=$2; jobs=$3
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd /workspace/agentrs-wt-clr/research/continual_learning
while read -r kind methods mems seed cfg; do
  [ -z "$kind" ] && continue
  case "$kind" in \#*) continue;; esac
  taskset -c "$cpu" /workspace/venvs/clr/bin/python dni/teams/E/cls_lab.py "$kind" --methods "$methods" --mem "$mems" \
      --seed "$seed" --cfg "${cfg:-{\}}" 2>&1 | grep --line-buffered -v -i warn
done < "$jobs" >> "dni/teams/E/logs/$log" 2>&1
echo "QUEUE DONE $(date)" >> "dni/teams/E/logs/$log"
