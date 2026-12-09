#!/bin/bash
# usage: run_lane3.sh <cpu>  — REHAB-C lane, revised 04:15Z (C1 deviation): C1 groups 1, 7, 9, 8 (skip DONE), then C2
# (seed 5), then C1 groups 10, 4, 11; groups 2/3/5 are subsumed by 7-11; group 6 (LabWorld / silent_rare seeds 10-19)
# is not scheduled.
CPU=$1
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 REHABC_CPU=$CPU
PY=/workspace/venvs/clr/bin/python
taskset -c $CPU $PY c1_usefulness.py --groups 1,7,9,8
taskset -c $CPU $PY c2_randomwalk.py
taskset -c $CPU $PY c1_usefulness.py --groups 10,4,11
echo LANE_DONE $CPU
