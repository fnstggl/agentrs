#!/bin/bash
# wave 2, critic's newfirst preset (K-D generator, imported read-only): EGL v1 with / without inversion (CPU 54)
cd /workspace/agentrs-wt-clr/research/continual_learning
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
PY="taskset -c 54 /workspace/venvs/clr/bin/python -m dni.teams.D.run_t2"
$PY --arm egl1 --preset newfirst --seeds 0 1 2
$PY --arm egl1_inv --preset newfirst --seeds 0 1 2
$PY --arm egl1_inv --preset calib --seeds 0 1 2
echo W2B9_DONE
