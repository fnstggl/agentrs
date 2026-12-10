#!/bin/bash
# wave 2, H-C4: EGL v1 + ablations + baselines on the stress presets (CPU 54 only)
cd /workspace/agentrs-wt-clr/research/continual_learning
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src:.
PY="taskset -c 54 /workspace/venvs/clr/bin/python -m dni.teams.D.run_t2"
for p in calib noisy lowdata big96 shuffled; do $PY --arm egl1 --preset $p --seeds 0 1 2 3 4; done
for p in lowdata big96; do $PY --arm egl1_nopool --preset $p --seeds 0 1 2 3 4; $PY --arm egl1_norefine --preset $p --seeds 0 1 2 3 4; done
for p in noisy lowdata big96; do for a in knn_r1 rf_r1 oracle_nmn; do $PY --arm $a --preset $p --seeds 0 1 2; done; done
$PY --arm egl1 --preset big --seeds 0 1 2
echo W2B1_DONE
