#!/bin/bash
cd /workspace/agentrs-wt-clr/research/continual_learning
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src:.
PY="taskset -c 54 /workspace/venvs/clr/bin/python -m dni.teams.D.run_t2"
while ! grep -q W2B5_DONE dni/teams/D/runs/w2_batch5.log; do sleep 15; done
$PY --arm eglp_clip_refine --preset mnist --seeds 3 4 --tag _s34
echo W2B6_DONE
