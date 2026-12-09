#!/bin/bash
# usage: vc_lane_phase.sh <cpu> <phase> [seeds]  — one VC1 phase on one CPU of the reviewer lane (96, 98, 99). Resumable.
cd "$(dirname "$0")/../../../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src
taskset -c $1 /workspace/venvs/clr/bin/python reviews/repro/code/REHAB-C-VERIFY/vc1_run.py --phase $2 --seeds ${3:-100-119}
echo PHASE_DONE $1 $2
