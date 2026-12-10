#!/bin/bash
# Main sweep behind RESULTS.md. Sequential, CPU 103 only, one thread per process.
# CRL config: det likelihood, uniform prior, tau_close=0.12, margin=8, no coalition (discovery: neutral).
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=/workspace/venvs/clr/bin/python
mkdir -p results/main results/cond
run() { echo "RUN $*"; taskset -c 103 $PY run_toy.py "$@" || echo "FAILED $*"; }
# 1. CRL variants + retrieval baselines, K=64, 5 seeds
for s in 0 1 2 3 4; do run --seed $s --K 64 --no-mlp --out results/main/crl_K64_s$s.json; done
# 2. MLP baselines K=64, 5 seeds (~8 min each)
for s in 0 1 2 3 4; do run --seed $s --K 64 --variants none --no-retrieval --out results/main/mlp_K64_s$s.json; done
# 3. stream conditions at K=64
for s in 0 1 2 3 4; do
  run --seed $s --K 64 --no-mlp --hidden 0   --out results/cond/hid0_s$s.json
  run --seed $s --K 64 --no-mlp --jitter 10  --out results/cond/scr_s$s.json
  run --seed $s --K 64 --no-mlp --passes 2   --out results/cond/p2_s$s.json
done
# 4. K sweep for CRL + retrieval
for K in 32 128; do for s in 0 1 2 3 4; do run --seed $s --K $K --no-mlp --out results/main/crl_K${K}_s$s.json; done; done
# 5. MLP hyper-parameter check (seed 0, K=64)
run --seed 0 --K 64 --variants none --no-retrieval --mlp_only mlp_joint,mlp_replay --mlp_lr 3e-3 --mlp_wd 1e-3 --mlp_steps 600 --out results/main/mlphpA_K64_s0.json
run --seed 0 --K 64 --variants none --no-retrieval --mlp_only mlp_joint,mlp_replay --mlp_lr 1e-3 --mlp_wd 1e-2 --mlp_width 1024 --out results/main/mlphpB_K64_s0.json
# 6. remaining MLP cells
for s in 0 1; do run --seed $s --K 128 --variants none --no-retrieval --out results/main/mlp_K128_s$s.json; done
for s in 0 1; do run --seed $s --K 64 --passes 2 --variants none --no-retrieval --out results/cond/p2mlp_s$s.json; done
for s in 0 1; do run --seed $s --K 32 --variants none --no-retrieval --out results/main/mlp_K32_s$s.json; done
echo MAIN_DONE
