#!/bin/bash
# second batch on CPUs 80-83 (after the smoke test): F1 nochannel s1, F1 shared s0
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src:scripts CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=2
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2"
PY=/workspace/venvs/crucible/bin/python
OUT=/workspace/crucible6-runs/m3-pilots/runs
DL=${1:-0}
taskset -c 80-81 $PY scripts/m3_pilot.py train --family F1_scout_forager --level 0 --arm nochannel --seed 1 --updates 1000 --deadline $DL --out $OUT/F1_scout_forager-L0-nochannel-s1 > $OUT/F1_scout_forager-L0-nochannel-s1.stdout 2>&1 &
taskset -c 82-83 $PY scripts/m3_pilot.py train --family F1_scout_forager --level 0 --arm shared --seed 0 --updates 1000 --deadline $DL --out $OUT/F1_scout_forager-L0-shared-s0 > $OUT/F1_scout_forager-L0-shared-s0.stdout 2>&1 &
wait
