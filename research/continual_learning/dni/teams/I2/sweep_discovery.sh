#!/bin/bash
# Discovery iterations (grower only, K=64, seeds 0-2). Sequential on CPU 103.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=/workspace/venvs/clr/bin/python
mkdir -p results/disc
for s in 0 1 2; do
  taskset -c 103 $PY run_toy.py --seed $s --K 64 --no-mlp --lik kt                 --out results/disc/kt_s$s.json
  taskset -c 103 $PY run_toy.py --seed $s --K 64 --no-mlp                          --out results/disc/det_s$s.json
  taskset -c 103 $PY run_toy.py --seed $s --K 64 --no-mlp --variants full --admit strict --out results/disc/strict_s$s.json
  taskset -c 103 $PY run_toy.py --seed $s --K 64 --no-mlp --variants full --coop 1 --out results/disc/coop_s$s.json
  taskset -c 103 $PY run_toy.py --seed $s --K 64 --no-mlp --variants full --passes 2 --out results/disc/det2p_s$s.json
  taskset -c 103 $PY run_toy.py --seed $s --K 64 --no-mlp --variants full --passes 2 --coop 1 --out results/disc/coop2p_s$s.json
done
echo SWEEP_DONE
