#!/bin/bash
# M3 learning pilots (validation only; workstream EL). Each run: 2 CPUs, 2 XLA intra-op threads (taskset).
# usage: m3_pilot_runs.sh <deadline_epoch_seconds>
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src:scripts CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=2
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2"
PY=/workspace/venvs/crucible/bin/python
OUT=/workspace/crucible6-runs/m3-pilots/runs
DL=${1:-0}
mkdir -p $OUT
run() {  # cpus family arm seed updates
  local name="$2-L0-$3-s$4"
  taskset -c $1 $PY scripts/m3_pilot.py train --family $2 --level 0 --arm $3 --seed $4 --updates $5 \
    --deadline $DL --out $OUT/$name > $OUT/$name.stdout 2>&1 &
}
run 24-25 F2_assay_novice channel 0 1600
run 26-27 F2_assay_novice channel 1 1600
run 28-29 F2_assay_novice channel 2 1600
run 30-31 F2_assay_novice nochannel 0 1600
run 32-33 F2_assay_novice nochannel 1 1600
run 34-35 F2_assay_novice nochannel 2 1600
run 36-37 F2_assay_novice shared 0 1600
run 38-39 F1_scout_forager channel 0 1000
run 84-85 F1_scout_forager channel 1 1000
run 86-87 F1_scout_forager nochannel 0 1000
wait
