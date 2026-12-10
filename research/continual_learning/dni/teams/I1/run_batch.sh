#!/bin/bash
# Batch of short (<2 min each) single-thread runs on CPU 103. Usage: bash run_batch.sh > logs/batch.log 2>&1 &
cd "$(dirname "$0")"
PY=/workspace/venvs/clr/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
ALL="frozen prior macro libra_syn libra libra_c rawmem_eq rawmem_inf"
for s in 0 1 2 3 4; do
  for pn in 0.5 1.0; do
    taskset -c 103 timeout 600 $PY toy_libra.py --kind curriculum --seeds $s --p_noise $pn --m_ret 2 --methods $ALL --out results/main
  done
done
for s in 0 1 2; do
  taskset -c 103 timeout 600 $PY toy_libra.py --kind flat --seeds $s --methods frozen macro libra libra_c --out results/adv
  taskset -c 103 timeout 600 $PY toy_libra.py --kind nocurr --seeds $s --p_noise 0.5 --m_ret 2 --methods frozen macro libra libra_c rawmem_eq --out results/adv
  taskset -c 103 timeout 600 $PY toy_libra.py --kind shuffled --seeds $s --p_noise 0.5 --m_ret 2 --methods frozen macro libra libra_c rawmem_eq --out results/adv
done
echo BATCH_DONE
