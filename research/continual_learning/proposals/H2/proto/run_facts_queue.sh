#!/bin/bash
# E1 queue: 10^4 facts (T=1000 x 10) then 10^5 facts (T=1000 x 100). One process at a time, 2 threads.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY=/workspace/venvs/clr/bin/python
TS="taskset -c 48-55,96-103"
Q=${1:-small}
if [ "$Q" = small ]; then
  for s in 0 1 2; do
    [ -f results/facts_psm_bitwise_grow_T1000_m10_n256_s$s.json ] || $TS $PY exp_facts.py --learner psm_bitwise_grow --tasks 1000 --facts_per_task 10 --n_sub 256 --seed $s
    $TS $PY exp_facts.py --learner psm_bitwise_grow --tasks 1000 --facts_per_task 10 --n_sub 256 --seed $s --gate mask --tag _maskgate
    $TS $PY exp_facts.py --learner psm_nullspace --tasks 1000 --facts_per_task 10 --n_sub 256 --seed $s
    $TS $PY exp_facts.py --learner psm_none --tasks 1000 --facts_per_task 10 --n_sub 256 --seed $s
    B=$($PY -c "import json;print(json.load(open('results/facts_psm_bitwise_grow_T1000_m10_n256_s$s.json'))['resources'][-1]['persistent_bytes'])")
    $TS $PY exp_facts.py --learner analytic --tasks 1000 --facts_per_task 10 --n_sub 256 --seed $s --match_bytes $B
    $TS $PY exp_facts.py --learner mlp_replay --tasks 1000 --facts_per_task 10 --n_sub 256 --seed $s --match_bytes $B
  done
else
  for s in 0 1 2; do
    $TS $PY exp_facts.py --learner psm_bitwise_grow --tasks 1000 --facts_per_task 100 --n_sub 1024 --seed $s --eval_every 250
  done
  B=$($PY -c "import json;print(json.load(open('results/facts_psm_bitwise_grow_T1000_m100_n1024_s0.json'))['resources'][-1]['persistent_bytes'])")
  $TS $PY exp_facts.py --learner analytic --tasks 1000 --facts_per_task 100 --n_sub 1024 --seed 0 --match_bytes $B --eval_every 250
  $TS $PY exp_facts.py --learner mlp_replay --tasks 1000 --facts_per_task 100 --n_sub 1024 --seed 0 --match_bytes $B --eval_every 250
  $TS $PY exp_facts.py --learner psm_nullspace --tasks 1000 --facts_per_task 100 --n_sub 1024 --seed 0 --eval_every 250
fi
