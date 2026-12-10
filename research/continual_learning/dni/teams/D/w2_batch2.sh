#!/bin/bash
# wave 2, H-C3: perception discovered as the first module (MNIST render), controls and killer baselines (CPU 54 only)
cd /workspace/agentrs-wt-clr/research/continual_learning
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src:.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY="taskset -c 54 /workspace/venvs/clr/bin/python -m dni.teams.D.run_t2"
while ! grep -q saved dni/teams/D/runs/clip_cache.log; do sleep 15; done
for a in eglp_pix eglp_pix_noem eglp_rf eglp_rf_noem eglp_clip eglp_clip_noem egl1_oracleperc \
         knn_r1 rf_r1 clip_knn_r1 clip_ridge_r1 clip_rf_r1; do
  $PY --arm $a --preset mnist --seeds 0 1 2
done
echo W2B2_DONE
