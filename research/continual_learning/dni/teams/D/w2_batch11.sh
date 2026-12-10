#!/bin/bash
# critic's newfirst structure on the MNIST render: CLIP front end + EGL v1 with / without inversion (CPU 54)
cd /workspace/agentrs-wt-clr/research/continual_learning
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
PY="taskset -c 54 /workspace/venvs/clr/bin/python -m dni.teams.D.run_t2"
$PY --arm eglp_clip_refine_inv --preset newfirst_mnist --seeds 0 1 2 --tag _v3
$PY --arm eglp_clip_refine --preset newfirst_mnist --seeds 0 1 2 --tag _v3
echo W2B11_DONE
