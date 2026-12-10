#!/bin/bash
# wave 2, critic's standing controls for H-C3: SYMBOLIC perception front end (k-means + hard EM + nearest class mean,
# no network) behind the same table library; CPU 54
cd /workspace/agentrs-wt-clr/research/continual_learning
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
PY="taskset -c 54 /workspace/venvs/clr/bin/python -m dni.teams.D.run_t2"
$PY --arm eglp_pix_nc_refine --preset mnist --seeds 0 1 2 --tag _v3
$PY --arm eglp_pix_nc --preset mnist --seeds 0 1 2 --tag _v3
$PY --arm eglp_clip_nc_refine --preset mnist --seeds 0 1 2 --tag _v3
echo W2B8_DONE
