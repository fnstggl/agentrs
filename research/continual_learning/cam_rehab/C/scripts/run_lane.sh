#!/bin/bash
# usage: run_lane.sh <cpu>   — one REHAB-C lane: C1 groups 1-3, then C2, then C1 groups 5, 4, 6 (cells are claimed by lock)
CPU=$1
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 REHABC_CPU=$CPU
PY=/workspace/venvs/clr/bin/python
taskset -c $CPU $PY c1_usefulness.py --groups 1,2,3
[ -f ../../../experiments/CAM-REHAB-C2/manifest.json ] && taskset -c $CPU $PY c2_randomwalk.py
taskset -c $CPU $PY c1_usefulness.py --groups 5,4,6
echo LANE_DONE $CPU
