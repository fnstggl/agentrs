#!/bin/bash
# RES-F background chain (one process at a time on CPU 51). Each step is resumable.
cd /workspace/agentrs-wt-clr/research/continual_learning
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=/workspace/venvs/clr/bin/python
for step in "experiments/RES-F-H3BOTH/run.py ext" "experiments/RES-F-MOMENTS/run.py" "experiments/RES-F-INTEGRITY/run.py" "experiments/RES-F-ROUTE/run.py all"; do
  echo "=== $(date -u +%H:%M:%S) $step"
  taskset -c 51 $PY $step
  echo "=== $(date -u +%H:%M:%S) exit $? $step"
done
echo CHAIN_DONE
