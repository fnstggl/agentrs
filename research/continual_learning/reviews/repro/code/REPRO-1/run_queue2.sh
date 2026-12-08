#!/bin/bash
# REPRO-1 queue 2. CPU 99: after X1 builder queue -> X1 independent -> H1 builder (E0, E0n, E3, E2 dense D1024).
#                  CPU 98: after PSM independent -> H1 independent parts, then H1 builder E9.
R=/workspace/agentrs-wt-clr/research/continual_learning
cd $R
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src
P=/workspace/venvs/clr/bin/python
C=reviews/repro/code/REPRO-1
L=$C/logs
(
  until [ -f $L/x1b_done.marker ]; do sleep 5; done
  taskset -c 99 $P $C/x1/indep_aen.py --seeds 0 1 2 1001 > $L/x1_indep.log 2>&1
  taskset -c 99 $P $C/h1/rerun_builder_h1.py E0 E0n E3 "E2:dense:64:0,7:D1024" > $L/h1b_a.log 2>&1
  echo done > $L/q2_cpu99.marker
) &
(
  while kill -0 "$1" 2>/dev/null; do sleep 5; done
  for part in exact span storage cap inter protect; do taskset -c 98 $P $C/h1/indep_hdam.py $part > $L/h1_indep_$part.log 2>&1; done
  taskset -c 98 $P $C/h1/rerun_builder_h1.py E9 > $L/h1b_e9.log 2>&1
  echo done > $L/q2_cpu98.marker
) &
wait
