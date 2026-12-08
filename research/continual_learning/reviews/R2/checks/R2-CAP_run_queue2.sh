#!/bin/bash
# R2-CAP queue 2: starts after queue 1 (QUEUE_DONE); one process at a time on CPU 49, 1 thread.
cd /workspace/agentrs-wt-clr/research/continual_learning
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src
P="taskset -c 49 /workspace/venvs/clr/bin/python"
C=reviews/R2/checks
until grep -q QUEUE_DONE $C/R2-CAP_run_queue.log 2>/dev/null; do sleep 5; done
run() { echo "$(date -u +%T) start $*" >> $C/R2-CAP_run_queue2.log; timeout 1200 $P "$@"; echo "$(date -u +%T) end $* rc=$?" >> $C/R2-CAP_run_queue2.log; }
run $C/R2-CAP_on_H1_label_capacity.py > $C/R2-CAP_on_H1_label_capacity.log 2>&1
run $C/R2-CAP_on_X2_fork_fresh_eval.py fork 1 > $C/R2-CAP_on_X2_fork_fresh_eval_fork_s1.log 2>&1
run $C/R2-CAP_on_X2_fork_fresh_eval.py decay 1 > $C/R2-CAP_on_X2_fork_fresh_eval_decay_s1.log 2>&1
run $C/R2-CAP_on_X2_fork_fresh_eval.py fork 2 > $C/R2-CAP_on_X2_fork_fresh_eval_fork_s2.log 2>&1
echo "$(date -u +%T) QUEUE2_DONE" >> $C/R2-CAP_run_queue2.log
