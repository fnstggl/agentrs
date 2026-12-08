#!/bin/bash
# Parallel-safe E3 runner for one seed: atomic mkdir locks prevent two queues from starting the same item.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY=/workspace/venvs/clr/bin/python; TS="taskset -c 48-55,96-103"
s=$1; shift
for item in "$@"; do
  ST=${item%%:*}; L=${item##*:}
  [ -f results/general_${ST}_${L}_s$s.json ] && continue
  mkdir results/.locks/${ST}_${L}_s$s 2>/dev/null || continue
  $TS $PY exp_general.py --stream $ST --learner $L --seed $s 2>&1 | grep -E "RESULT|Error|Traceback"
done
