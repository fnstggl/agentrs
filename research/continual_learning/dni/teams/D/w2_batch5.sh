#!/bin/bash
# wave 2, H-C3: equal-feedback comparison (CLIP / random features + composition refinement) and seeds 3-4 (CPU 54)
cd /workspace/agentrs-wt-clr/research/continual_learning
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src:.
PY="taskset -c 54 /workspace/venvs/clr/bin/python -m dni.teams.D.run_t2"
$PY --arm eglp_clip_refine --preset mnist --seeds 0 1 2
$PY --arm eglp_rf_refine --preset mnist --seeds 0 1 2
for a in eglp_pix_refine eglp_pix eglp_pix_selftrain eglp_clip; do $PY --arm $a --preset mnist --seeds 3 4 --tag _s34; done
echo W2B5_DONE
