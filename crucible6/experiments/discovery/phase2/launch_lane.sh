#!/bin/bash
# Phase 2 pilot: run jobs sequentially on one sub-lane (PROTOCOL.md section 11). Each job resumes automatically when
# its state file exists and is not finished. Launch detached so it survives the shell:
#   nohup setsid experiments/discovery/phase2/launch_lane.sh L1 40-43,106-108 cam:0:1000000:21600 cam:1:1000000:21600 \
#       > /workspace/crucible6-runs/exp/phase2/logs/lane-L1.log 2>&1 < /dev/null &
# job = arm:seed:budget:wall_seconds (wall = hard `timeout` per job; the run is resumable after it)
set -u
LANE=$1; CPUS=$2; shift 2
C6="$(cd "$(dirname "$0")/../../.." && pwd)"
ROOT=${PHASE2_ROOT:-/workspace/crucible6-runs/exp/phase2}
PY=${PHASE2_PY:-/workspace/venvs/crucible/bin/python}
mkdir -p "$ROOT/logs"
N=0
IFS=, read -ra parts <<< "$CPUS"
for p in "${parts[@]}"; do
  if [[ $p == *-* ]]; then N=$((N + ${p#*-} - ${p%-*} + 1)); else N=$((N + 1)); fi
done
cd "$C6" || exit 1
echo "[$(date -u +%FT%TZ)] lane $LANE cpus $CPUS ($N) pid $$ jobs: $*"
for job in "$@"; do
  IFS=: read -r arm seed budget wall <<< "$job"
  run="$arm-s$seed"
  state="$ROOT/runs/$run/state.json"
  extra=""
  if [[ -f $state ]]; then
    st=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['status'])" "$state")
    if [[ $st == completed || $st == budget_exhausted ]]; then
      echo "[$(date -u +%FT%TZ)] $run already $st; skipped"; continue
    fi
    extra="--resume"
  fi
  df_free=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)
  if (( df_free < 16 )); then
    echo "[$(date -u +%FT%TZ)] free disk ${df_free} GB < 16 GB: stopping the lane before $run"; exit 3
  fi
  pre=""
  if [[ $arm == cam* ]]; then pre="LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4"; fi
  echo "[$(date -u +%FT%TZ)] start $run budget $budget wall ${wall}s $extra"
  env CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu PYTHONPATH=src OMP_NUM_THREADS=$N MKL_NUM_THREADS=$N MKL_DYNAMIC=FALSE \
      XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=$N" $pre \
      taskset -c "$CPUS" timeout -k 120 "$wall" "$PY" experiments/discovery/phase2/phase2_pilot.py train \
      --arm "$arm" --seed "$seed" --max-transitions "$budget" --cpus "$CPUS" $extra \
      >> "$ROOT/logs/$run.log" 2>&1
  rc=$?
  echo "[$(date -u +%FT%TZ)] end $run rc=$rc"
done
echo "[$(date -u +%FT%TZ)] lane $LANE done"
