#!/bin/bash
# after the control run on CPU 98: rerun the E-B9 x3 cells that failed (X3Learner deep-copy bug, fixed in
# src/clr/mech/baselines.py at 00:00 UTC; the failure happened after training, in the few-shot copy) and the
# evaluator-side context-identifiability check
cd /workspace/agentrs-wt-clr/research/continual_learning
while kill -0 1926002 2>/dev/null; do sleep 10; done
until [ -f results/RES-E/EB9/no_context__oracle-factored__s1.json ]; do sleep 10; done
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p results/RES-E/superseded/EB9_x3_failed
for s in 0 1; do
  for c in calib codes no_context; do
    f=results/RES-E/EB9/${c}__x3__s${s}.FAILED.json
    [ -f $f ] && mv $f results/RES-E/superseded/EB9_x3_failed/
  done
  taskset -c 98 /workspace/venvs/clr/bin/python experiments/RES-E-EB9/run.py $s >> results/RES-E/logs/eb9_x3rerun.log 2>&1
done
taskset -c 98 /workspace/venvs/clr/bin/python experiments/RES-E-EB10/check_ctx_identifiability.py > results/RES-E/logs/ctx_ident.log 2>&1
echo X3RERUN_DONE >> results/RES-E/logs/eb9_x3rerun.log
