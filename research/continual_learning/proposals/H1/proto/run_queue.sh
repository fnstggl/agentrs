#!/bin/bash
# Runs the H1 experiment queue, at most $P processes at a time, 2 BLAS threads each, on the research CPU lane.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=/workspace/venvs/clr/bin/python
P=${P:-3}
W='until [ -f ../results/E4_tune_$S.json ]; do sleep 20; done;'
{
echo "$PY exp_generalize.py comp tune > ../logs/E4_tune_comp.log 2>&1"
echo "$PY exp_generalize.py cigauss tune > ../logs/E4_tune_cigauss.log 2>&1"
echo "$PY exp_generalize.py digits tune > ../logs/E4_tune_digits.log 2>&1"
echo "$PY persist_test.py > ../logs/E6.log 2>&1"
echo "$PY exp_interference.py > ../logs/E3.log 2>&1"
echo "$PY exp_capacity.py arrow 0,1,2 64 > ../logs/E2_arrow.log 2>&1"
echo "$PY exp_capacity.py wta 0,1,2 64 > ../logs/E2_wta.log 2>&1"
echo "$PY exp_capacity.py approx 0,1,2 64 > ../logs/E2_approx.log 2>&1"
echo "$PY exp_protect.py > ../logs/E9.log 2>&1"
for S in digits cigauss comp; do
  for G in kernel routed mlp hybrid sketch; do
    echo "S=$S; ${W} $PY exp_generalize.py $S $G > ../logs/E4_${S}_${G}.log 2>&1"
  done
done
echo "$PY exp_capacity.py dense 0,1,2 8 > ../logs/E2_dense_d8.log 2>&1"
echo "$PY exp_storage.py nnz > ../logs/E8.log 2>&1"
echo "$PY exp_storage.py measure > ../logs/E1.log 2>&1"
} | xargs -P "$P" -I{} taskset -c 48-55,96-103 bash -c '{}'
echo QUEUE_DONE
