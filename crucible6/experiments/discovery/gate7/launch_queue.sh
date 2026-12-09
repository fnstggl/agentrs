#!/bin/bash
# Gate 7 pilot run queue (PROTOCOL section 11). Run the WHOLE script under the lane:
#   taskset -c 28-29,84-85 nohup experiments/discovery/gate7/launch_queue.sh [jobs.txt] > <log> 2>&1 &
# Two workers (sub-lanes 28,84 and 29,85) take jobs "arm family seed" in order; a job is claimed atomically (mkdir),
# skipped when its run is completed, resumed (--resume) when its state exists unfinished. Before each launch: the
# worktree must be clean (tracked files) and free disk >= 15 GB, else the worker stops. One process per run.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
C6="$(cd "$HERE/../../.." && pwd)"
JOBS="${1:-$HERE/jobs.txt}"
ROOT="${GATE7_ROOT:-/workspace/crucible6-runs/g7}"
PY=/workspace/venvs/crucible/bin/python
WALL="${GATE7_JOB_WALL:-3h}"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu PYTHONPATH=src OMP_NUM_THREADS=1 MKL_DYNAMIC=FALSE
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
cd "$C6" || exit 1
CLAIMS="$ROOT/queue/claims-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$CLAIMS" "$ROOT/logs"
echo "[$(date -u +%FT%TZ)] queue $JOBS claims $CLAIMS affinity $(taskset -cp $$ | sed 's/.*: //')"

worker() {
  local lane="$1" arm fam seed id st status extra free
  while read -r arm fam seed; do
    [ -z "${arm:-}" ] && continue
    case "$arm" in \#*) continue ;; esac
    id="$arm-$fam-s$seed"
    mkdir "$CLAIMS/$id" 2>/dev/null || continue
    st="$ROOT/runs/$id/state.json"
    extra=""
    if [ -f "$st" ]; then
      status=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$st")
      case "$status" in completed|budget_exhausted) echo "[$(date -u +%FT%TZ)] $lane $id: $status, skipped"; continue ;; esac
      extra="--resume"
    fi
    if [ -n "$(git -C "$C6" status --porcelain --untracked-files=no)" ]; then
      echo "[$(date -u +%FT%TZ)] $lane: worktree dirty, worker stops before $id"; rmdir "$CLAIMS/$id"; return 1
    fi
    free=$(df --output=avail -B1G /workspace | tail -1 | tr -d ' ')
    if [ "$free" -lt 15 ]; then
      echo "[$(date -u +%FT%TZ)] $lane: free disk ${free} GB < 15, worker stops before $id"; rmdir "$CLAIMS/$id"; return 1
    fi
    echo "[$(date -u +%FT%TZ)] $lane $id: start $extra (commit $(git -C "$C6" rev-parse --short HEAD), free ${free} GB)"
    taskset -c "$lane" timeout "$WALL" "$PY" experiments/discovery/gate7/gate7_pilot.py train --arm "$arm" \
      --family "$fam" --seed "$seed" $extra >> "$ROOT/logs/$id.log" 2>&1
    echo "[$(date -u +%FT%TZ)] $lane $id: exit $?"
  done < "$JOBS"
}

worker 28,84 &
sleep 20
worker 29,85 &
wait
echo "[$(date -u +%FT%TZ)] queue done"
