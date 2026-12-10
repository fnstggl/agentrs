#!/bin/bash
# wave 2: rerun the perception arms that ran before the frame-alignment fix (relative criterion) (CPU 54)
cd /workspace/agentrs-wt-clr/research/continual_learning
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src:.
PY="taskset -c 54 /workspace/venvs/clr/bin/python -m dni.teams.D.run_t2"
while ! grep -q "eglp_rf_noem.*seed 0" dni/teams/D/runs/w2_batch2.log; do sleep 15; done
$PY --arm eglp_pix --preset mnist --seeds 0 1 2
$PY --arm eglp_pix_noem --preset mnist --seeds 0 1 2
$PY --arm eglp_rf --preset mnist --seeds 0 1 2 --tag _v2
echo W2B4_DONE
