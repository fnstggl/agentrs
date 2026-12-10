#!/bin/bash
# EGL main run + ablations on dev seeds (CPU 55 only, one thread).
cd /workspace/agentrs-wt-clr/research/continual_learning
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src:.
PY=/workspace/venvs/clr/bin/python
taskset -c 55 $PY -m dni.teams.D.run_t2 --arm egl --seeds 0 1 2 3 4 --curve
taskset -c 55 $PY -m dni.teams.D.run_t2 --arm egl_r2 --seeds 0 1 2 3 4
taskset -c 55 $PY -m dni.teams.D.run_t2 --arm egl_nodefer --seeds 0 1 2 3 4
taskset -c 55 $PY -m dni.teams.D.run_t2 --arm egl_nomacro --seeds 0 1 2 3 4
taskset -c 55 $PY -m dni.teams.D.run_t2 --arm egl --preset shuffled --seeds 0 1 2 3 4
taskset -c 55 $PY -m dni.teams.D.run_t2 --arm egl --preset lowdata --seeds 0 1 2 3 4
taskset -c 55 $PY -m dni.teams.D.run_t2 --arm egl --preset big --seeds 0 1 2
echo EGL_BATCH_DONE
