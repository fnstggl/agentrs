#!/bin/bash
# REHAB-C-VERIFY lane (CPU 96 only, 1 thread): CAM-REHAB-VC1 primary -> secondary -> markov (optional). Resumable.
cd "$(dirname "$0")/../../../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src
PY=/workspace/venvs/clr/bin/python
R=reviews/repro/code/REHAB-C-VERIFY
taskset -c 96 $PY $R/vc_register.py CAM-REHAB-VC1 started "lane start"
for ph in primary secondary markov; do
  taskset -c 96 $PY $R/vc1_run.py --phase $ph --seeds 100-119
done
echo LANE_DONE
