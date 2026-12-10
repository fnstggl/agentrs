#!/bin/bash
# second EGL batch (CPU 55), started after calib_egl.sh finishes
cd /workspace/agentrs-wt-clr/research/continual_learning
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src:.
PY=/workspace/venvs/clr/bin/python
while ! grep -q EGL_BATCH_DONE dni/teams/D/runs/calib_egl.log; do sleep 20; done
taskset -c 55 $PY -m dni.teams.D.run_t2 --arm egl --preset scrambled --seeds 0 1 2
taskset -c 55 $PY -m dni.teams.D.run_t2 --arm knn_r3 --preset scrambled --seeds 0 1 2
taskset -c 55 $PY -m dni.teams.D.run_t2 --arm oracle_nmn --preset scrambled --seeds 0 1 2
echo EGL_BATCH2_DONE
