#!/bin/bash
# N1 wave 1: representation x memory x lifetime on real trajectories (AMAGO), matched algorithm / data / evaluation.
# Every arm: training worlds 100-355 (Path B's), train features only, evaluation on unseen worlds 0-15 with all 8
# features (4 train + 4 held-out), 1M environment steps (Path B: 200k), evaluations every 100k steps.
set -euo pipefail
CAM_NUM_HOME="${CAM_NUM_HOME:-/workspace/cam-num}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$CAM_NUM_HOME/experiments/n1"
mkdir -p "$OUT" "$CAM_NUM_HOME/logs"
STEPS="${STEPS:-1000000}"
COMMON="--env_steps $STEPS --eval_every_steps 100000 --parallel_actors 64 --batches_per_epoch 150 --batch_size 32"
run() {  # name, args...
  local name="$1"; shift
  if [ -f "$OUT/$name/run.json" ] && grep -q finished "$OUT/$name/run.json"; then echo "skip $name"; return; fi
  nohup "$REPO/cam_numerical/scripts/run_isolated.sh" amago "$REPO/cam_numerical/scripts/train_amago_servicelab.py" \
    $COMMON "$@" --out "$OUT/$name" > "$CAM_NUM_HOME/logs/n1_$name.log" 2>&1 &
  echo "started $name pid $!"
}
# GPU sharing: many small learners on one GPU run under NVIDIA MPS (daemon: CUDA_MPS_PIPE_DIRECTORY=$CAM_NUM_HOME/mps/pipe
# nvidia-cuda-mps-control -d); without it they time-slice and each runs several times slower.
K1_REPS="${K1_REPS-pca full parsed random}"; K1_FF="${K1_FF-pca}"; K8_REPS="${K8_REPS-pca full parsed}"   # empty = none
K1="--episodes_per_epoch 5 --batches_per_epoch 94 --batch_size 256"   # 5120 timesteps per update and ~75 replayed per new step, as the k8 arms
for rep in $K1_REPS; do run "k1_${rep}_tf" --rep $rep --k 1 --seq_model transformer $K1; done
for rep in $K1_FF; do run "k1_${rep}_ff" --rep $rep --k 1 --seq_model ff $K1; done
for rep in $K8_REPS; do run "k8_${rep}_tf" --rep $rep --k 8 --seq_model transformer; done
