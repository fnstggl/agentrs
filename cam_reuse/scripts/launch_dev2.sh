#!/bin/bash
# Path B development variants (world-model warmup, Plan2Explore scale) on two worlds; GPU 2 only.
export CUDA_VISIBLE_DEVICES=2 CAM_LIVE_HOME=/workspace/cam-reuse/cam_live_home OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
E=${E:-/workspace/cam-reuse/experiments/dev2}; mkdir -p $E
PY=/workspace/cam-reuse/venvs/cam-reuse/bin/python
B='"wm_steps":16,"ac_steps":16,"ac_start_wm_updates":300'
for w in 0 1; do
  nohup $PY scripts/run_servicelab.py --agent arrow --world $w --objectives train3 --threads 3 --out $E/warm_w$w --device cuda --cfg "{$B}" > $E/warm_w$w.log 2>&1 &
  nohup $PY scripts/run_servicelab.py --agent arrow --world $w --objectives train3 --threads 3 --out $E/p2e01_w$w --device cuda --cfg "{$B,\"expl_intr_scale\":0.1}" > $E/p2e01_w$w.log 2>&1 &
  nohup $PY scripts/run_servicelab.py --agent arrow --world $w --objectives train3 --threads 3 --out $E/p2e1_w$w --device cuda --cfg "{$B,\"expl_intr_scale\":1.0}" > $E/p2e1_w$w.log 2>&1 &
done
