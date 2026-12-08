#!/bin/bash
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY=/workspace/venvs/clr/bin/python; TS="taskset -c 48-55,96-103"
for s in 0 1 2; do
  for P in novel_verified verified none; do
    [ -f results/growth_${P}_sig0.05_s$s.json ] && continue
    $TS $PY exp_growth.py --seed $s --policy $P 2>&1 | grep -E "RESULT|Error|Traceback"
  done
done
