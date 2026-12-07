#!/bin/bash
# M3 diagnostic pilot (validation only): (a) silence-biased symbol-head initialisation (declared prior, b = 4.0, both
# arms) vs the default runs at equal updates; (b) continuations of default F2 runs toward ~25M agent-steps.
# usage: m3_diag_runs.sh <deadline_epoch_seconds>
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src:scripts CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=2
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2"
PY=/workspace/venvs/crucible/bin/python
R=/workspace/crucible6-runs/m3-pilots/runs
D=/workspace/crucible6-runs/m3-pilots/diag
DL=$1
mkdir -p $D
sb() {  # cpus arm seed
  local n=F2_assay_novice-L0-$2-s$3-sb4
  taskset -c $1 $PY scripts/m3_pilot.py train --family F2_assay_novice --level 0 --arm $2 --seed $3 --updates 1600 \
    --silence-bias 4.0 --deadline $DL --out $D/$n > $D/$n.stdout 2>&1 &
}
cont() {  # cpus source-run
  local n=$2-long
  local seed=$(echo $2 | sed 's/.*-s\([0-9]\)$/\1/'); local arm=$(echo $2 | sed 's/F2_assay_novice-L0-\(.*\)-s[0-9]$/\1/')
  taskset -c $1 $PY scripts/m3_pilot.py train --family F2_assay_novice --level 0 --arm $arm --seed $seed --updates 3050 \
    --continue-finished $R/$2 --deadline $DL --out $D/$n > $D/$n.stdout 2>&1 &
}
sb 24-25 channel 0
sb 26-27 channel 1
sb 28-29 nochannel 0
sb 30-31 nochannel 1
cont 32-33 F2_assay_novice-L0-nochannel-s1
cont 34-35 F2_assay_novice-L0-channel-s1
cont 36-37 F2_assay_novice-L0-channel-s0
cont 38-39 F2_assay_novice-L0-nochannel-s0
wait
