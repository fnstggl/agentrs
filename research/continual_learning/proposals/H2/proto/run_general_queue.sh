#!/bin/bash
# E3 queue. usage: run_general_queue.sh STREAM "learner1 learner2 ..."
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY=/workspace/venvs/clr/bin/python; TS="taskset -c 48-55,96-103"
ST=$1; LS=$2
for s in 0 1 2; do
  for L in $LS; do
    [ -f results/general_${ST}_${L}_s$s.json ] && continue
    $TS $PY exp_general.py --stream $ST --learner $L --seed $s 2>&1 | grep -E "RESULT|Error|Traceback" 
  done
done
# region-gate ablation (CI only), appended
if [ "$ST" = ci ] && [ -n "$REGION" ]; then
  for s in 0 1 2; do
    [ -f results/general_ci_psm_bitwise_s${s}_regiongate.json ] && continue
    $TS $PY exp_general.py --stream ci --learner psm_bitwise --seed $s --tag _regiongate --hp '{"gate":"sigwm","wm_theta":0.5,"seal_every":5}' 2>&1 | grep -E "RESULT|Error|Traceback"
  done
fi
