#!/bin/bash
# Evaluate the 8 L1i pilot runs (final checkpoints) on the 128 L1i validation worlds; 2 CPUs per evaluation.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src:scripts CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=2
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2"
PY=/workspace/venvs/crucible/bin/python
R=/workspace/crucible6-runs/m3-pilots/l1i
CPUS=(24-25 26-27 28-29 30-31 32-33 34-35 36-37 38-39)
i=0
for d in $R/F2_assay_novice-L1i-*-sb?; do
  [ -d "$d" ] || continue
  taskset -c ${CPUS[$i]} $PY scripts/m3_pilot.py eval --run $d --ckpt final --episodes 2 > $d.eval_final.log 2>&1 &
  i=$((i + 1))
done
wait
