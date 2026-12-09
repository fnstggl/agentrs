#!/bin/bash
# Phase 2 pilot: D3 / D1 / D2 scoring jobs in order, each waiting until every seed's kept checkpoint at its budget
# exists (phase2_pilot.py score --wait). Launch detached:
#   nohup setsid experiments/discovery/phase2/score_queue.sh 109-111 ppo:100000 ppo:1000000 ... \
#       >> /workspace/crucible6-runs/exp/phase2/logs/score-queue.log 2>&1 < /dev/null &
# job = arm:budget[:seeds]   (seeds default 0,1,2)
set -u
CPUS=$1; shift
C6="$(cd "$(dirname "$0")/../../.." && pwd)"
ROOT=${PHASE2_ROOT:-/workspace/crucible6-runs/exp/phase2}
PY=${PHASE2_PY:-/workspace/venvs/crucible/bin/python}
N=0
IFS=, read -ra parts <<< "$CPUS"
for p in "${parts[@]}"; do
  if [[ $p == *-* ]]; then N=$((N + ${p#*-} - ${p%-*} + 1)); else N=$((N + 1)); fi
done
cd "$C6" || exit 1
echo "[$(date -u +%FT%TZ)] score queue cpus $CPUS pid $$ jobs: $*"
for job in "$@"; do
  IFS=: read -r arm budget seeds <<< "$job"
  seeds=${seeds:-0,1,2}
  pre=""
  if [[ $arm == cam* ]]; then pre="LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4"; fi
  echo "[$(date -u +%FT%TZ)] start score $arm@$budget seeds $seeds"
  env CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu PYTHONPATH=src OMP_NUM_THREADS=$N MKL_NUM_THREADS=$N MKL_DYNAMIC=FALSE \
      XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=$N" $pre \
      taskset -c "$CPUS" timeout -k 120 43200 "$PY" experiments/discovery/phase2/phase2_pilot.py score \
      --arm "$arm" --budget "$budget" --seeds "$seeds" --wait >> "$ROOT/logs/score-$arm-$budget.log" 2>&1
  echo "[$(date -u +%FT%TZ)] end score $arm@$budget rc=$?"
done
echo "[$(date -u +%FT%TZ)] score queue done"
