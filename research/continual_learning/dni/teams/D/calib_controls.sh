#!/bin/bash
# Tier-2 calibration of the controls on dev seeds (CPU 54 only, one thread). PIDs are written to runs/calib.pids.
cd /workspace/agentrs-wt-clr/research/continual_learning
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src:.
PY=/workspace/venvs/clr/bin/python
for arm in knn_r1 knn_r2 knn_r3 rf_r1 rf_r2 rf_r3 rf_global oracle_nmn mlp_joint; do
  taskset -c 54 $PY -m dni.teams.D.run_t2 --arm $arm --seeds 0 1 2 3 4
done
for arm in conv_joint conv_replay conv_joint_ftall conv_fresh; do
  taskset -c 54 $PY -m dni.teams.D.run_t2 --arm $arm --seeds 0 1 2
done
# soft modularity costs ~13 CPU-min per seed: seed 0 ran separately (runs/t2_soft_modular_joint_calib_try.json)
taskset -c 54 $PY -m dni.teams.D.run_t2 --arm soft_modular_joint --seeds 1 2 --tag _s12
echo CALIB_DONE
