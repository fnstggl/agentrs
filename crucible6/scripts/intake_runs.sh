#!/bin/bash
# PPO with the declared `intake` signal (D6-22) on ladder levels, VALIDATION worlds only; resumable (re-running this
# script continues from the newest checkpoint of each run; finished seeds are skipped). CPUs 80-95 only.
#   bash crucible6/scripts/intake_runs.sh "0 3" "0 1" 15000000 [learner]
set -u
LEVELS=${1:-"0 3"}
SEEDS=${2:-"0 1"}
STEPS=${3:-15000000}
LEARNER=${4:-ppo_rnn}
ROOT=/workspace/crucible6-runs/intake
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=16
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=4"
for L in $LEVELS; do
  OUT=$ROOT/L${L}-${LEARNER}-intake
  if [ -f "$OUT/summary.json" ]; then echo "skip $OUT"; continue; fi
  mkdir -p "$OUT"
  echo "[$(date +%H:%M:%S)] start L$L $LEARNER seeds $SEEDS"
  taskset -c 80-95 /workspace/venvs/crucible/bin/python -u scripts/l1_run.py --pilot --level "$L" --mode intake \
    --learner "$LEARNER" --seeds $SEEDS --agent-steps "$STEPS" --devices 4 --workers 8 --ckpt-every 5 \
    --run-id "intake-L${L}-${LEARNER}" --out "$OUT" >> "$OUT/run.log" 2>&1
  echo "[$(date +%H:%M:%S)] end L$L $LEARNER rc=$?"
done
