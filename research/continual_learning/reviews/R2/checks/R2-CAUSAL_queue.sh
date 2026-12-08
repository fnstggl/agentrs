#!/bin/bash
# R2-CAUSAL sequential check queue (CPU 50, 1 thread). Usage: bash R2-CAUSAL_queue.sh name1 name2 ...
# each name = suffix of reviews/R2/checks/R2-CAUSAL_on_<name>.py ; stdout -> .out next to the script.
cd "$(dirname "$0")/../../.."
for n in "$@"; do
  echo "START $n $(date -u +%FT%TZ)" >> reviews/R2/checks/R2-CAUSAL_queue.log
  PYTHONDONTWRITEBYTECODE=1 taskset -c 50 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 /workspace/venvs/clr/bin/python reviews/R2/checks/R2-CAUSAL_on_$n.py \
    > reviews/R2/checks/R2-CAUSAL_on_$n.out 2>&1
  echo "END $n rc=$? $(date -u +%FT%TZ)" >> reviews/R2/checks/R2-CAUSAL_queue.log
done
