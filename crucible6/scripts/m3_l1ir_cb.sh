#!/bin/bash
# Step 1 (D6-53): L1i-r no-channel feasibility pilot WITH the declared count bonus - seeds 0 and 1, 2,500 updates (20.48M agent-steps) each, directly on
# L1i-r (recorded 1,024-world training pool), 4 XLA devices x 2 threads per seed (lead, speed only), the curriculum pilot's learner
# hyperparameters (m3_pilot.HP, sym_ent 0.005, no silence prior); then each seed's final checkpoint is evaluated on the
# L1i-r 128-world validation pool.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src:scripts CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=2
PY=/workspace/venvs/crucible/bin/python
OUT=/workspace/crucible6-runs/m3-pilots/l1ir_cb
mkdir -p $OUT
run_seed() {
  local s=$1 c=$2 ce=$3
  local d=$OUT/F2-L1i-r-nochannel-cb-s$s
  XLA_FLAGS="--xla_force_host_platform_device_count=4 --xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2" \
  taskset -c $c $PY scripts/m3_pilot.py train --family F2_assay_novice --level L1i-r --arm nochannel --seed $s \
    --updates 2500 --devices 4 --count-bonus --ckpt-every 250 --out $d > $d.stdout 2>&1
  XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2" \
  taskset -c $ce $PY scripts/m3_pilot.py eval --run $d --ckpt final --episodes 2 > $d.eval.log 2>&1
}
run_seed 0 24-31 24-25 &
run_seed 1 32-39 32-33 &
wait
