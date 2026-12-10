#!/bin/bash
cd /workspace/agentrs-wt-clr/research/continual_learning
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src:.
PY=/workspace/venvs/clr/bin/python
taskset -c 54 $PY -m dni.teams.D.run_t2 --arm egl_t05 --preset noisy --seeds 0 1 2
taskset -c 54 $PY -m dni.teams.D.run_t2 --arm egl_t05 --preset lowdata --seeds 0 1 2
taskset -c 54 $PY -m dni.teams.D.run_t2 --arm egl_t05 --seeds 0 1 2
echo EGL_BATCH4_DONE
