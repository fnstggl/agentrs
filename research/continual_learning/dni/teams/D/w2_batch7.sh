#!/bin/bash
# wave 2, H-C3/H-C5 final: EM restarts selected by MDL (6), 5 seeds (CPU 54)
cd /workspace/agentrs-wt-clr/research/continual_learning
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src:.
PY="taskset -c 54 /workspace/venvs/clr/bin/python -m dni.teams.D.run_t2"
$PY --arm eglp_pix_refine --preset mnist --seeds 0 1 2 3 4 --tag _v3
$PY --arm eglp_clip_refine --preset mnist --seeds 0 1 2 3 4 --tag _v3
$PY --arm eglp_pix --preset mnist --seeds 0 1 2 3 4 --tag _v3
$PY --arm eglp_pix_selftrain --preset mnist --seeds 0 1 2 3 4 --tag _v3
$PY --arm eglp_rf_refine --preset mnist --seeds 0 1 2 --tag _v3
echo W2B7_DONE
