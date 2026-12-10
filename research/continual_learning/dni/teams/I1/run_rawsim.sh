#!/bin/bash
cd "$(dirname "$0")"
PY=/workspace/venvs/clr/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for s in 0 1 2 3 4; do for pn in 0.5 1.0; do
  taskset -c 103 timeout 900 $PY rawmem_sim.py --seeds $s --p_noise $pn --out results/rawsim
done; done
echo RAWSIM_DONE
