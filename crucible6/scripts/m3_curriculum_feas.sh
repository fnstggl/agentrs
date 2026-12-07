#!/bin/bash
# Feasibility pilot for the declared two-stage curriculum (VALIDATION only; no-channel arm only, seeds 0 and 1):
# stage 1 = F2 L0 (1,024 training worlds) for U1 updates, stage 2 = F2 L1i (recorded 1,024-world pool) continuing the
# same learner (params, optimiser, one LR schedule annealed over U1 + U2) for U2 updates. Then evaluations:
# stage-1 final on L0 and on L1i validation, stage-2 final on L1i validation.
# usage: m3_curriculum_feas.sh U1 U2
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src:scripts CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=2
PY=/workspace/venvs/crucible/bin/python
OUT=/workspace/crucible6-runs/m3-pilots/curriculum
U1=$1; U2=$2; TOT=$((U1 + U2))
mkdir -p $OUT
CPUS=(24-31 32-39)
run_seed() {
  local s=$1 c=$2
  local s1=$OUT/F2-L0-nochannel-s$s-stage1 s2=$OUT/F2-L1i-nochannel-s$s-stage2
  export XLA_FLAGS="--xla_force_host_platform_device_count=4 --xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2"
  taskset -c $c $PY scripts/m3_pilot.py train --family F2_assay_novice --level 0 --arm nochannel --seed $s \
    --updates $TOT --stop-at $U1 --n-train-worlds 1024 --devices 4 --ckpt-every 250 --out $s1 > $s1.stdout 2>&1
  taskset -c $c $PY scripts/m3_pilot.py train --family F2_assay_novice --level L1i --arm nochannel --seed $s \
    --updates $TOT --continue-finished $s1 --devices 4 --ckpt-every 250 --out $s2 > $s2.stdout 2>&1
  export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2"
  taskset -c ${c%-*}-$(( ${c%-*} + 1 )) $PY scripts/m3_pilot.py eval --run $s2 --ckpt final --episodes 2 > $s2.eval.log 2>&1 &
  taskset -c $(( ${c%-*} + 2 ))-$(( ${c%-*} + 3 )) $PY scripts/m3_pilot.py eval --run $s1 --ckpt final --episodes 2 --eval-level L1i > $s1.eval_L1i.log 2>&1 &
  taskset -c $(( ${c%-*} + 4 ))-$(( ${c%-*} + 5 )) $PY scripts/m3_pilot.py eval --run $s1 --ckpt final --episodes 2 > $s1.eval_L0.log 2>&1 &
  wait
}
run_seed 0 ${CPUS[0]} &
run_seed 1 ${CPUS[1]} &
wait
