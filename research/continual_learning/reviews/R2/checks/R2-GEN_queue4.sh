#!/bin/bash
# R2-GEN fourth queue: after QUEUE3_DONE. X1 stdstream rerun with a wider lam grid.
cd /workspace/agentrs-wt-clr/research/continual_learning
E="taskset -c 50 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TORCH_THREADS=1 PYTHONPATH=src"
P=/workspace/venvs/clr/bin/python
C=reviews/R2/checks
LOG=$C/R2-GEN_queue.log
until grep -q QUEUE3_DONE $LOG; do sleep 10; done
run() { name=$1; shift; echo "$(date -u +%FT%TZ) START $name $*" >> $LOG
        ( time $E $P $C/$name.py "$@" ) >> $C/$name.out 2>&1; echo "$(date -u +%FT%TZ) END $name $* rc=$?" >> $LOG; }
run R2-GEN_on_X1_stdstream
echo "$(date -u +%FT%TZ) QUEUE4_DONE" >> $LOG
