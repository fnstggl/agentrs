#!/bin/bash
# R2-GEN second queue: starts after R2-GEN_queue.sh logs QUEUE_DONE (one process at a time on CPU 50).
cd /workspace/agentrs-wt-clr/research/continual_learning
E="taskset -c 50 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TORCH_THREADS=1 PYTHONPATH=src"
P=/workspace/venvs/clr/bin/python
C=reviews/R2/checks
LOG=$C/R2-GEN_queue.log
until grep -q QUEUE_DONE $LOG; do sleep 10; done
run() { name=$1; shift; echo "$(date -u +%FT%TZ) START $name $*" >> $LOG
        ( time $E $P $C/$name.py "$@" ) >> $C/$name.out 2>&1; echo "$(date -u +%FT%TZ) END $name $* rc=$?" >> $LOG; }
run R2-GEN_on_X1_order 0
echo "$(date -u +%FT%TZ) QUEUE2_DONE" >> $LOG
