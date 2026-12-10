#!/bin/bash
# re-run seed 2 (world generation previously failed on novel level-3 probes) after batch1 finishes
cd "$(dirname "$0")"
PY=/workspace/venvs/clr/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
until grep -q BATCH_DONE logs/batch1.log; do sleep 15; done
ALL="frozen prior macro libra_syn libra libra_c rawmem_eq rawmem_inf"
for pn in 0.5 1.0; do
  taskset -c 103 timeout 600 $PY toy_libra.py --kind curriculum --seeds 2 --p_noise $pn --m_ret 2 --methods $ALL --out results/main
done
echo SEED2_DONE
