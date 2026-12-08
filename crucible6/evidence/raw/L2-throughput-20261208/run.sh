#!/bin/bash
# L2 v4 training throughput (D6-72; development measurement, never evidence). CPUs 40-47, 4 XLA devices x 2 threads.
set -u
cd /workspace/agentrs-wt-c6-el8/crucible6
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=8
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2"
R=/workspace/crucible6-runs/l2-throughput
PY=/workspace/venvs/crucible/bin/python
run() {  # name arm store updates
  taskset -c 40-47 $PY -u scripts/l2_train.py --arm $2 --transition-store $3 --updates $4 --chunk 10 --ckpt-every 20 \
    --devices 4 --workers 8 --out $R/$1 > $R/$1.stdout 2>&1
  echo "$1 exit $?"
}
run predictive predictive 0 40
run predictive-store16 predictive 16 40
run modelfree modelfree 0 40
run action-blind action_blind 0 20
echo done
