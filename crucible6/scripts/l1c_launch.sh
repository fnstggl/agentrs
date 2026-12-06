#!/bin/bash
# L1-C registered training (DO NOT RUN before the lead confirms registration). CPUs 24-55: two l1_run.py --train-only
# processes in parallel at 16 CPUs each (4 XLA host devices): run-A seeds 0 2 4 on 24-39, run-B seeds 1 3 on 40-55.
# Resumable: re-running this script resumes each run from its newest checkpoint (finished seeds are skipped).
set -u
if env | grep -qi salt; then echo "refusing: a salt-like environment variable is set" >&2; exit 1; fi
cd "$(dirname "$0")/.."
if [ -n "$(git status --porcelain -- src scripts)" ]; then echo "refusing: src/ or scripts/ are dirty" >&2; exit 1; fi
ROOT=/workspace/crucible6-runs/l1c
mkdir -p "$ROOT"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=16
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=4"
COMMON="--train-only --level 0 --mode intake --learner ppo_rnn --level-train-worlds 1024 --agent-steps 50000000 \
--devices 4 --workers 8 --ckpt-every 5 --experiment-id L1-C-L0-ppo_rnn-intake-v1"
launch() {   # name cpus seeds...
  local NAME=$1 CPUS=$2; shift 2
  mkdir -p "$ROOT/$NAME"
  nohup taskset -c "$CPUS" /workspace/venvs/crucible/bin/python -u scripts/l1_run.py $COMMON --seeds "$@" \
    --run-id "l1c-$NAME" --out "$ROOT/$NAME" >> "$ROOT/$NAME/run.log" 2>&1 &
  echo "launched $NAME on CPUs $CPUS seeds $* (pid $!)"
}
launch run-A 24-39 0 2 4
launch run-B 40-55 1 3
