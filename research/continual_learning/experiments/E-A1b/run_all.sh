#!/bin/bash
# E-A1b one-command reproducibility path (CPUs 52-53, 1 BLAS thread per process). Resumable: finished cells are skipped.
set -u
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src
PY=/workspace/venvs/clr/bin/python
L=results/E-A1b/logs; mkdir -p $L
taskset -c 52 $PY experiments/E-A1b/run.py env
# lane 52: c08 original script, R1, half of R2, half of F ; lane 53: other halves
( taskset -c 52 $PY experiments/E-A1b/run.py c08orig            >> $L/lane52.log 2>&1
  taskset -c 52 $PY experiments/E-A1b/run.py worker --stage R1  >> $L/lane52.log 2>&1
  taskset -c 52 $PY experiments/E-A1b/run.py worker --stage R2 --wid 0 --nw 2 >> $L/lane52.log 2>&1
  taskset -c 52 $PY experiments/E-A1b/run.py worker --stage F  --wid 0 --nw 2 >> $L/lane52.log 2>&1 ) &
( taskset -c 53 $PY experiments/E-A1b/run.py worker --stage R2 --wid 1 --nw 2 >> $L/lane53.log 2>&1
  taskset -c 53 $PY experiments/E-A1b/run.py worker --stage F  --wid 1 --nw 2 >> $L/lane53.log 2>&1 ) &
wait
# second pass retries cells that failed once
taskset -c 52 $PY experiments/E-A1b/run.py worker --stage R1 >> $L/lane52.log 2>&1
taskset -c 52 $PY experiments/E-A1b/run.py worker --stage R2 >> $L/lane52.log 2>&1
taskset -c 52 $PY experiments/E-A1b/run.py worker --stage F  >> $L/lane52.log 2>&1
taskset -c 52 $PY experiments/E-A1b/run.py finalize >> $L/lane52.log 2>&1
taskset -c 52 $PY experiments/E-A1b/analyze.py >> $L/analyze.log 2>&1
