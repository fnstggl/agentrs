#!/bin/bash
# sequential jobs on CPU 49 after es2: main meta-test, then oracle re-tuning + oracle meta-test.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.:../../..
PY=/workspace/venvs/clr/bin/python
cd "$(dirname "$0")"
taskset -c 49 $PY metaval_baselines.py es2 > runs/metaval_baselines_es2.log 2>&1
taskset -c 49 $PY run_test.py es2 main perm5,rot10,clipdil5,perm20,mix20,clipcil10 3 100 main > runs/test_main.log 2>&1
for f in rot10 clipdil5 perm20 mix20 clipcil10 perm5; do
  taskset -c 49 $PY run_tune.py $f 100 500 2 oracle oracle > runs/tune_oracle_$f.log 2>&1
done
taskset -c 49 $PY run_test.py es2 oracle rot10,clipdil5,perm20,mix20,clipcil10,perm5 3 100 oracle > runs/test_oracle.log 2>&1
echo DONE >> runs/test_oracle.log
