#!/bin/bash
# N5 evaluation protocol. beta (the weight of the learned advantage on Ornith's candidate prior) is selected on
# validation worlds 16-31 (never used for training or for the final comparison), then Ornith's candidate prior alone
# (beta 0) and the selected beta are evaluated on the held-out worlds 0-15 (all 8 features, each objective from an
# empty context, sampled at temperature 1 — the conditions of CAM Reuse's frozen-Ornith arm).
# usage: n5_eval.sh select CRITIC_DIR "0 1 3"   |   n5_eval.sh final CRITIC_DIR BETA
set -euo pipefail
CAM_NUM_HOME="${CAM_NUM_HOME:-/workspace/cam-num}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
mode="$1"; critic="$2"; E="$CAM_NUM_HOME/experiments/n5"
run() {  # out worlds beta
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$REPO/cam_numerical/scripts/run_isolated.sh" ornith \
    "$REPO/cam_numerical/scripts/ornith_servicelab.py" --mode eval --worlds "$2" --critic "$critic/critic.pt" \
    --beta "$3" --seed 7 --out "$1" > "$CAM_NUM_HOME/logs/n5_$(basename "$1").log" 2>&1
}
if [ "$mode" = select ]; then
  for b in $3; do run "$E/select_w16-31_beta$b" 16-31 "$b"; done
else
  run "$E/final_w0-15_beta0" 0-15 0
  run "$E/final_w0-15_beta$3" 0-15 "$3"
fi
