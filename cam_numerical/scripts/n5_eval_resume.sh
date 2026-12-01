#!/bin/bash
# Resumable N5 evaluation: waits for any running N5 eval, skips betas whose selection result exists, selects beta on
# worlds 16-31 by realised return, then runs the final comparison on worlds 0-15. (Replaces n5_eval_only.sh after
# that script was edited while running.)
set -uo pipefail
CAM_NUM_HOME="${CAM_NUM_HOME:-/workspace/cam-num}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
S="$REPO/cam_numerical/scripts"; E="$CAM_NUM_HOME/experiments/n5"; L="$CAM_NUM_HOME/logs"
while pgrep -f "ornith_servicelab.py --mode eval" > /dev/null; do sleep 30; done
evalrun() {  # out worlds beta features
  [ -f "$1/eval_summary.jsonl" ] && return 0
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$S/run_isolated.sh" ornith "$S/ornith_servicelab.py" --mode eval \
    --worlds "$2" --critic "$E/critic_full/critic.pt" --beta "$3" --features "$4" --seed 7 --out "$1" \
    > "$L/n5_$(basename "$1").log" 2>&1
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
