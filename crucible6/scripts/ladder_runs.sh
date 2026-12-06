#!/bin/bash
# Learnability-ladder pilots (validation pools only): plain PPO and PPO+RND per level, 1 seed, ~3.1M agent-steps,
# the L1 pilot hyperparameters (PPO ent_coef 0.05; RND int_coef 1.0). CPUs 80-95 only.
#   bash crucible6/scripts/ladder_runs.sh "0 1 2" [seed]
set -u
LEVELS=${1:-"0 1 2"}
SEED=${2:-0}
ROOT=/workspace/crucible6-runs/ladder
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=16
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=4"
for L in $LEVELS; do
  for LEARNER in ppo_rnn ppo_rnd; do
    OUT=$ROOT/L${L}-${LEARNER}-s${SEED}
    if [ -f "$OUT/summary.json" ]; then echo "skip $OUT"; continue; fi
    rm -rf "$OUT"; mkdir -p "$OUT"
    echo "[$(date +%H:%M:%S)] start L$L $LEARNER"
    taskset -c 80-95 /workspace/venvs/crucible/bin/python -u scripts/l1_run.py --pilot --level "$L" --learner "$LEARNER" \
      --seeds "$SEED" --agent-steps 3000000 --devices 4 --workers 8 --out "$OUT" > "$OUT/run.log" 2>&1
    echo "[$(date +%H:%M:%S)] end L$L $LEARNER rc=$?"
  done
done
