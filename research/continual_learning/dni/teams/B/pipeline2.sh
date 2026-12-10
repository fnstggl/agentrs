#!/bin/bash
# after pipeline1: (a) the iteration-50 phi of es2 everywhere (selection robustness / meta-overfitting diagnostic);
# (b) ORACLE meta-training of LCO on the rotation family (es3rot) and its test in and out of its family.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.:../../..
PY=/workspace/venvs/clr/bin/python
cd "$(dirname "$0")"
taskset -c 49 $PY diag_features.py > runs/diag_features.log 2>&1
taskset -c 49 $PY run_test.py es2 main perm5,rot10,clipdil5,perm20,mix20,clipcil10 3 100 phi:es2:final:lco_it50 > runs/test_it50.log 2>&1
taskset -c 49 $PY run_meta.py es3rot 30 8 0.02 0.02 -6.2146 7.5 rot > runs/meta_es3rot.log 2>&1
taskset -c 49 $PY run_test.py es2 main rot10,mix20,perm5,perm20,clipdil5 3 100 phi:es3rot:best:lco_rottrained > runs/test_rottrained.log 2>&1
echo DONE >> runs/test_rottrained.log
