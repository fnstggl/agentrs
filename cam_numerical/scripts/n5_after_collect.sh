#!/bin/bash
# N5 pipeline after the Ornith collection finishes (each step logged under $CAM_NUM_HOME/logs/n5_*):
#  1. critic on all collected decisions (+ offline diagnostics), belief probes, consequence models (CPU/GPU light)
#  2. Ornith's real episodes -> AMAGO demonstration files; launch N1d (numerical learner + Ornith demonstrations)
#  3. beta selection on validation worlds 16-31 (4 objectives per world: the 4 held-out features) by mean realised
#     return — no oracle information is used for the choice
#  4. final: Ornith's candidate prior (beta 0) and the selected beta on held-out worlds 0-15 (all 8 features)
set -uo pipefail
CAM_NUM_HOME="${CAM_NUM_HOME:-/workspace/cam-num}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
S="$REPO/cam_numerical/scripts"
E="$CAM_NUM_HOME/experiments/n5"
C="$E/collect_eps25_s1"
L="$CAM_NUM_HOME/logs"
iso() { "$S/run_isolated.sh" "$@"; }
iso amago "$S/train_ornith_critic.py" --data "$C" --out "$E/critic_full" --epochs 40 > "$L/n5_critic_full.log" 2>&1
iso amago "$S/probe_belief.py" "$C" "$E/probe_belief_full.json" > "$L/n5_probe_full.log" 2>&1
iso amago "$S/train_consequence_model.py" "$C" "$E/consequence_full.json" > "$L/n5_consequence_full.log" 2>&1
iso amago "$S/store_to_amago.py" "$C/experience.sqlite" "$CAM_NUM_HOME/data/demos/ornith_collect_eps25_s1" > "$L/n5_demos.log" 2>&1
"$S/launch_wave2.sh" n1d >> "$L/n5_demos.log" 2>&1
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
