#!/bin/bash
# REPRO-1 queue 3 (replaces the CPU-98 branch of run_queue2.sh, killed at ~22:25 UTC):
# CPU 99 now: H1 independent parts; CPU 98 after the PSM independent run ($1): H1 builder E9.
R=/workspace/agentrs-wt-clr/research/continual_learning
cd $R
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src
P=/workspace/venvs/clr/bin/python
C=reviews/repro/code/REPRO-1
L=$C/logs
(
  for part in exact span storage cap inter protect; do taskset -c 99 $P $C/h1/indep_hdam.py $part > $L/h1_indep_$part.log 2>&1; done
  echo done > $L/q3_cpu99.marker
) &
(
  while kill -0 "$1" 2>/dev/null; do sleep 5; done
  taskset -c 98 $P $C/h1/rerun_builder_h1.py E9 > $L/h1b_e9.log 2>&1
  echo done > $L/q3_cpu98.marker
) &
wait
