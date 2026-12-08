#!/bin/bash
# R2-GEN third queue: after QUEUE2_DONE. More seeds for the learned/causal region arms and a longer (T=100) run.
cd /workspace/agentrs-wt-clr/research/continual_learning
E="taskset -c 50 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TORCH_THREADS=1 PYTHONPATH=src"
P=/workspace/venvs/clr/bin/python
C=reviews/R2/checks
LOG=$C/R2-GEN_queue.log
until grep -q QUEUE2_DONE $LOG; do sleep 10; done
run() { name=$1; shift; echo "$(date -u +%FT%TZ) START $name $*" >> $LOG
        ( time $E $P $C/$name.py "$@" ) >> $C/$name.out 2>&1; echo "$(date -u +%FT%TZ) END $name $* rc=$?" >> $LOG; }
run R2-GEN_on_H2_region learned 1
run R2-GEN_on_H2_region learned 2
run R2-GEN_on_H2_region causal 1
run R2-GEN_on_H2_region causal 2
run R2-GEN_on_H2_region randlin 0 100
run R2-GEN_on_H2_region causal 0 100
echo "$(date -u +%FT%TZ) QUEUE3_DONE" >> $LOG
