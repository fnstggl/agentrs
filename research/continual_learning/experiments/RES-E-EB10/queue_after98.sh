#!/bin/bash
# waits for the CPU-98 queue, then runs the interactive E-B10 control comparison (seed 0) on CPU 98
cd /workspace/agentrs-wt-clr/research/continual_learning
while kill -0 1922143 2>/dev/null; do sleep 10; done
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
taskset -c 98 /workspace/venvs/clr/bin/python experiments/RES-E-EB10/run_control.py 0 3 1 2 4 5 >> results/RES-E/logs/eb10control.log 2>&1
echo CONTROL_DONE >> results/RES-E/logs/eb10control.log
