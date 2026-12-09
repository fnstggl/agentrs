#!/bin/bash
# REHAB-C-VERIFY lane CPU 99: CAM-REHAB-VC2 persistence spot check, then REX fresh seeds. Resumable.
cd "$(dirname "$0")/../../../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src
PY=/workspace/venvs/clr/bin/python
R=reviews/repro/code/REHAB-C-VERIFY
taskset -c 99 $PY $R/vc_register.py CAM-REHAB-VC2 started "lane 99 start"
taskset -c 99 $PY $R/vc2_run.py --phase persist
taskset -c 99 $PY $R/vc2_run.py --phase rex --seeds 100-119
echo LANE_DONE
