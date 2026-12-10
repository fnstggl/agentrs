#!/bin/bash
# guarded variants (program-level mixture with the frozen prior) vs unguarded, same seeds/streams
cd "$(dirname "$0")"
PY=/workspace/venvs/clr/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
M="frozen macro macro_g libra_c libra_cg"
for s in 0 1 2 3 4; do for pn in 0.5 1.0; do
  taskset -c 103 timeout 900 $PY toy_libra.py --kind curriculum --seeds $s --p_noise $pn --methods $M --out results/guard
done; done
for s in 0 1 2; do
  taskset -c 103 timeout 900 $PY toy_libra.py --kind flat --seeds $s --methods $M --out results/guard
done
echo GUARD_DONE
