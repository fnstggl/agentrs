#!/bin/bash
# RES-E run queue for CPU 98 (one process at a time, 1 thread)
cd /workspace/agentrs-wt-clr/research/continual_learning
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=/workspace/venvs/clr/bin/python
for s in 0 1 2; do taskset -c 98 $PY experiments/RES-E-CAL/run.py $s >> results/RES-E/logs/cal.log 2>&1; done
for s in 0 1 2; do taskset -c 98 $PY experiments/RES-E-EB6/run.py $s >> results/RES-E/logs/eb6.log 2>&1; done
echo QUEUE98_DONE >> results/RES-E/logs/cal.log
