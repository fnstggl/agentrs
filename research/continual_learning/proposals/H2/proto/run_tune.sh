#!/bin/bash
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY=/workspace/venvs/clr/bin/python; TS="taskset -c 48-55,96-103"
$TS $PY tune_general.py --stream comp --T 40 --grid 3 --mode none > logs/tune_comp_g3_none.log 2>&1
$TS $PY tune_general.py --stream comp --T 40 --grid 3 --mode bitwise --budget 8 > logs/tune_comp_g3_b8.log 2>&1
$TS $PY tune_general.py --stream comp --T 40 --grid 2 --mode none > logs/tune_comp_g2_none.log 2>&1
