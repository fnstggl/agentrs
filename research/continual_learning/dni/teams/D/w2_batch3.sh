#!/bin/bash
# wave 2, H-C3 follow-up: perception refinement from composition feedback vs a self-training control (CPU 54)
cd /workspace/agentrs-wt-clr/research/continual_learning
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src:.
PY="taskset -c 54 /workspace/venvs/clr/bin/python -m dni.teams.D.run_t2"
while ! grep -q W2B1_DONE dni/teams/D/runs/w2_batch1.log; do sleep 15; done
$PY --arm eglp_pix_refine --preset mnist --seeds 0 1 2
$PY --arm eglp_pix_selftrain --preset mnist --seeds 0 1 2
echo W2B3_DONE
