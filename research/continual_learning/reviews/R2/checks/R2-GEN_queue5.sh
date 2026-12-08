#!/bin/bash
# R2-GEN fifth queue: after QUEUE4_DONE. Resume the X1 fairness check (dev results cached in its JSON).
cd /workspace/agentrs-wt-clr/research/continual_learning
E="taskset -c 50 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TORCH_THREADS=1 PYTHONPATH=src"
P=/workspace/venvs/clr/bin/python
C=reviews/R2/checks
LOG=$C/R2-GEN_queue.log
until grep -q QUEUE4_DONE $LOG; do sleep 10; done
echo "$(date -u +%FT%TZ) START R2-GEN_on_X1_fairness (resume)" >> $LOG
( time $E $P $C/R2-GEN_on_X1_fairness.py ) >> $C/R2-GEN_on_X1_fairness.out 2>&1
echo "$(date -u +%FT%TZ) END R2-GEN_on_X1_fairness rc=$?" >> $LOG
echo "$(date -u +%FT%TZ) QUEUE5_DONE" >> $LOG
