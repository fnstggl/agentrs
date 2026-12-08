## Appendix: reproduce

```
cd research/continual_learning/proposals/H1/proto
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY="taskset -c 48-55,96-103 /workspace/venvs/clr/bin/python"
$PY exp_exactness.py                                  # E0
$PY exp_storage.py formulas; $PY exp_storage.py span  # E1 formulas, span dimension
$PY exp_storage.py measure                            # E1 measured (needs ~6 GB RSS for dense D = 16,384)
for g in dense routed arrow wta approx; do $PY exp_capacity.py $g 0,1,2 64; done    # E2
$PY exp_capacity.py dense 0,1,2 8                     # E2, low-dimensional keys
$PY exp_interference.py                               # E3
for s in comp cigauss digits; do $PY exp_generalize.py $s tune; done                # seed-99 tuning
for s in comp cigauss digits; do for g in hybrid kernel routed sketch mlp; do $PY exp_generalize.py $s $g; done; done
$PY exp_generalize.py comp tpr                        # E4 structured (tensor-product) features
$PY persist_test.py                                   # E6 (spawns fresh processes)
$PY exp_storage.py nnz                                # E8
$PY exp_protect.py                                    # E9 (~15 min/seed on a shared core)
$PY analyze.py                                        # -> results/SUMMARY.md
```
`run_queue.sh` runs the whole list with 3 parallel slots. Every script writes JSON into `../results/` and is
deterministic given its seeds (generalisation runs are resumable per (seed, config)).
