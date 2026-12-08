#!/bin/bash
# R2-GEN sequential check queue: one process at a time on CPU 50, 1 thread. Logs: <check>.out next to each script.
cd /workspace/agentrs-wt-clr/research/continual_learning
E="taskset -c 50 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TORCH_THREADS=1 PYTHONPATH=src"
P=/workspace/venvs/clr/bin/python
C=reviews/R2/checks
LOG=$C/R2-GEN_queue.log
run() { name=$1; shift; echo "$(date -u +%FT%TZ) START $name $*" >> $LOG
        ( time $E $P $C/$name.py "$@" ) >> $C/$name${SUFFIX}.out 2>&1; echo "$(date -u +%FT%TZ) END $name $* rc=$?" >> $LOG; }
# run R2-GEN_on_X1_admission (done)
# run R2-GEN_on_X1_novelcombo (done)
run R2-GEN_on_H2_decomp
SUFFIX= run R2-GEN_on_H2_region randlin 0
run R2-GEN_on_H2_region learned 0
run R2-GEN_on_H2_region causal 0
run R2-GEN_on_X1_stdstream
run R2-GEN_on_X1_fairness
run R2-GEN_on_H2_region randlin 1
run R2-GEN_on_H2_region randlin 2
echo "$(date -u +%FT%TZ) QUEUE_DONE" >> $LOG
