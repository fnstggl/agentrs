#!/bin/bash
# Wave 2. N1b: AMAGO with semantic action heads (actions scored by their representation, heads.py), otherwise the
# wave-1 configuration (same replay ratio, worlds, evaluation). N2: DreamerV3 (dreamerv3-torch, unmodified) on the
# same tables / worlds / evaluation: imagination vs real-trajectory learning.
# usage: launch_wave2.sh [n1b_k8|n1b_k1|n2]...
set -euo pipefail
CAM_NUM_HOME="${CAM_NUM_HOME:-/workspace/cam-num}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
mkdir -p "$CAM_NUM_HOME/logs"
launch() {  # out_dir venv script args...
  local out="$1" venv="$2" script="$3"; shift 3
  if [ -f "$out/run.json" ] && grep -q finished "$out/run.json"; then echo "skip $out"; return; fi
  if [ -d "$out" ]; then echo "exists (not finished), refusing to overwrite: $out"; return; fi
  mkdir -p "$(dirname "$out")"
  nohup "$REPO/cam_numerical/scripts/run_isolated.sh" "$venv" "$REPO/cam_numerical/scripts/$script" "$@" \
    --out "$out" > "$CAM_NUM_HOME/logs/$(basename "$(dirname "$out")")_$(basename "$out").log" 2>&1 &
  echo "started $out pid $!"
}
E="$CAM_NUM_HOME/experiments"
for what in "$@"; do
  case "$what" in
    n1b_k8) for rep in parsed pca full; do
        launch "$E/n1b/k8_${rep}_sem" amago train_amago_servicelab.py --rep $rep --k 8 --heads semantic \
          --env_steps 2000000 --eval_every_steps 100000 --parallel_actors 64 --batches_per_epoch 150 --batch_size 32
      done ;;
    n1b_k1) for rep in parsed pca full; do
        launch "$E/n1b/k1_${rep}_sem" amago train_amago_servicelab.py --rep $rep --k 1 --heads semantic \
          --env_steps 2000000 --eval_every_steps 100000 --parallel_actors 64 --episodes_per_epoch 5 \
          --batches_per_epoch 94 --batch_size 256
      done ;;
    n2) for rep in pca parsed; do
        launch "$E/n2/dreamer_k1_${rep}" dreamer train_dreamer_servicelab.py --rep $rep --k 1 \
          --env_steps 1000000 --eval_every_steps 100000 --envs 16 --train_ratio 32
      done ;;
    *) echo "unknown wave part $what"; exit 1 ;;
  esac
done
