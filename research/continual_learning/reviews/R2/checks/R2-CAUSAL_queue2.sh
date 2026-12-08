#!/bin/bash
# R2-CAUSAL sequential check queue (CPU 49, 1 thread). Usage: bash R2-CAUSAL_queue2.sh name1 name2:arg ...
# name = suffix of reviews/R2/checks/R2-CAUSAL_on_<name>.py ; optional ':'-separated args are passed to the script;
# stdout -> R2-CAUSAL_on_<name>[_<args>].out next to the script.
cd "$(dirname "$0")/../../.."
for spec in "$@"; do
  n="${spec%%:*}"; args=""; tag=""
  if [[ "$spec" == *:* ]]; then args="${spec#*:}"; args="${args//:/ }"; tag="_s${args%% *}"; fi
  echo "START $spec $(date -u +%FT%TZ)" >> reviews/R2/checks/R2-CAUSAL_queue.log
  PYTHONDONTWRITEBYTECODE=1 taskset -c 49 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 /workspace/venvs/clr/bin/python reviews/R2/checks/R2-CAUSAL_on_$n.py $args \
    > reviews/R2/checks/R2-CAUSAL_on_$n$tag.out 2>&1
  echo "END $spec rc=$? $(date -u +%FT%TZ)" >> reviews/R2/checks/R2-CAUSAL_queue.log
done
