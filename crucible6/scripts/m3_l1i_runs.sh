#!/bin/bash
# M3 L1i validation pilot (D6-39): C0 (channel) and C5 (no-channel) x silence prior {0, 4} x seeds {0, 1}, 50M agent-steps
# each (6,104 updates of 64 worlds x 2 bodies x 64 steps), data parallel over D XLA host devices per run.
# usage: m3_l1i_runs.sh "<cpuset run 1>" ... "<cpuset run 8>"   (8 cpusets, each with D CPUs per device thread pair)
# env: DEVICES (default 2), THREADS (XLA intra-op threads per process; default = CPUs in the set / DEVICES)
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src:scripts CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
PY=/workspace/venvs/crucible/bin/python
OUT=/workspace/crucible6-runs/m3-pilots/l1i
D=${DEVICES:-2}
UPDATES=6104
mkdir -p $OUT
i=0
for arm in channel nochannel; do
  for sb in 0 4; do
    for seed in 0 1; do
      cpus=${@:$((i + 1)):1}
      n=$(echo $cpus | tr ',' '\n' | awk -F- '{ if (NF == 2) s += $2 - $1 + 1; else s += 1 } END { print s }')
      th=${THREADS:-$(( n / D > 0 ? n / D : 1 ))}
      name=F2_assay_novice-L1i-$arm-s$seed-sb$sb
      XLA_FLAGS="--xla_force_host_platform_device_count=$D --xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$th" \
      OMP_NUM_THREADS=$th taskset -c $cpus $PY scripts/m3_pilot.py train --family F2_assay_novice --level L1i --arm $arm \
        --seed $seed --updates $UPDATES --silence-bias $sb --devices $D --ckpt-every 250 --out $OUT/$name \
        > $OUT/$name.stdout 2>&1 &
      i=$((i + 1))
    done
  done
done
wait
