#!/bin/bash
# Evaluate the diagnostic runs: silence-prior runs at update 1100 (shared with the default runs' common checkpoint),
# continuations at update 2500 (common to all four) and the no-channel continuations at their final (3050).
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src:scripts CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=2
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2"
PY=/workspace/venvs/crucible/bin/python
D=/workspace/crucible6-runs/m3-pilots/diag
ev() { taskset -c $1 $PY scripts/m3_pilot.py eval --run $D/$2 --ckpt $3 --episodes 2 > $D/$2.eval_$3.log 2>&1 & }
ev 24-25 F2_assay_novice-L0-channel-s0-sb4 ckpt_01100
ev 26-27 F2_assay_novice-L0-channel-s1-sb4 ckpt_01100
ev 28-29 F2_assay_novice-L0-nochannel-s0-sb4 ckpt_01100
ev 30-31 F2_assay_novice-L0-nochannel-s1-sb4 ckpt_01100
ev 32-33 F2_assay_novice-L0-channel-s0-long ckpt_02500
ev 34-35 F2_assay_novice-L0-channel-s1-long ckpt_02500
ev 36-37 F2_assay_novice-L0-nochannel-s0-long ckpt_02500
ev 38-39 F2_assay_novice-L0-nochannel-s1-long ckpt_02500
ev 80-81 F2_assay_novice-L0-nochannel-s0-long final
ev 82-83 F2_assay_novice-L0-nochannel-s1-long final
ev 84-85 F2_assay_novice-L0-channel-s0-sb4 final
ev 86-87 F2_assay_novice-L0-nochannel-s0-sb4 final
wait
