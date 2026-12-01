#!/bin/bash
# N5 evaluation half only (beta selection on worlds 16-31 by realised return, then the final comparison on 0-15);
# the analysis half (critic, probes, consequence models, demonstrations) is in n5_after_collect.sh.
set -uo pipefail
CAM_NUM_HOME="${CAM_NUM_HOME:-/workspace/cam-num}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
S="$REPO/cam_numerical/scripts"
E="$CAM_NUM_HOME/experiments/n5"
C="$E/collect_eps25_s1"
L="$CAM_NUM_HOME/logs"
iso() { "$S/run_isolated.sh" "$@"; }
evalrun() {  # out worlds beta features
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True iso ornith "$S/ornith_servicelab.py" --mode eval --worlds "$2" \
    --critic "$E/critic_full/critic.pt" --beta "$3" --features "$4" --seed 7 --out "$1" > "$L/n5_$(basename "$1").log" 2>&1
}
best=0; bestR=-1
for b in ${BETAS:-0 10 30}; do
  evalrun "$E/select_w16-31_beta$b" 16-31 "$b" test
  R=$(python3 -c "import json;print(json.loads(open('$E/select_w16-31_beta$b/eval_summary.jsonl').readline())['all_return'])")
  echo "select beta=$b return=$R" >> "$L/n5_select.log"
  if python3 -c "import sys; sys.exit(0 if float('$R') > float('$bestR') else 1)"; then best=$b; bestR=$R; fi
done
echo "selected beta=$best" >> "$L/n5_select.log"
evalrun "$E/final_w0-15_beta0" 0-15 0 all
[ "$best" != 0 ] && evalrun "$E/final_w0-15_beta$best" 0-15 "$best" all
echo done >> "$L/n5_select.log"
