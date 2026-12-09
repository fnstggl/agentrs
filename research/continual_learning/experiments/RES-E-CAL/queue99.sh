#!/bin/bash
# RES-E run queue for CPU 99 (one process at a time, 1 thread)
cd /workspace/agentrs-wt-clr/research/continual_learning
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=/workspace/venvs/clr/bin/python
for s in 0 1 2; do taskset -c 99 $PY experiments/RES-E-EB4/run.py $s >> results/RES-E/logs/eb4.log 2>&1; done
for s in 0 1 2; do taskset -c 99 $PY experiments/RES-E-EB10/run_proxy.py $s >> results/RES-E/logs/eb10proxy.log 2>&1; done
for s in 0 1 2; do taskset -c 99 $PY experiments/RES-E-EB9/run.py $s >> results/RES-E/logs/eb9.log 2>&1; done
echo QUEUE99_DONE >> results/RES-E/logs/eb4.log
