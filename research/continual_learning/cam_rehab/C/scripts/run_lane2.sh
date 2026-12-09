#!/bin/bash
# usage: run_lane2.sh <cpu> [c2]  — REHAB-C lane, revised priority (C1 deviation 00:40Z): [C2 first if "c2"], then C1
# groups 1 (seeds 0-4, all decisive arms), 7 (item-10 arms seeds 5-19), 9 (LabWorld / silent_rare seeds 0-4),
# 8 (rehab arms seeds 5-9), 10 (LabWorld / silent_rare seeds 5-9), 4 (noretr, sparse), 11 (rehab arms seeds 10-19),
# then anything left of groups 2, 3, 5, 6. Cells are claimed by lock; DONE cells are skipped.
CPU=$1
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 REHABC_CPU=$CPU
PY=/workspace/venvs/clr/bin/python
[ "$2" = "c2" ] && taskset -c $CPU $PY c2_randomwalk.py
taskset -c $CPU $PY c1_usefulness.py --groups 1,7,9,8,10,4,11,2,3,5,6
taskset -c $CPU $PY c2_randomwalk.py
taskset -c $CPU $PY c1_usefulness.py --groups 1,7,9,8,10,4,11,2,3,5,6
echo LANE_DONE $CPU
