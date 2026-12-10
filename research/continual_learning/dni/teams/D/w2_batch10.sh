#!/bin/bash
cd /workspace/agentrs-wt-clr/research/continual_learning
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
PY="taskset -c 54 /workspace/venvs/clr/bin/python -m dni.teams.D.kcurve"
$PY --arm eglp_clip_refine --preset mnist --seeds 0 1 2
$PY --arm eglp_pix_refine --preset mnist --seeds 0 1 2
$PY --arm egl1 --preset lowdata --seeds 0 1 2 --ks 1 2 4
$PY --arm egl1 --preset noisy --seeds 0 1 2
echo W2B10_DONE
