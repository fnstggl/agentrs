#!/bin/bash
# WS-CAMV job queue on one physical core (+ its hyperthread): runs its jobs in order, each bounded by a timeout.
#   experiments/camv/queue.sh <cpus> <job> [<job> ...]
# jobs:
#   train:<FAM>:<ARM>:<SEED>          train (resumes an unfinished run; skips a completed one)
#   exteval:<ARM>:<SEED>              evaluate WS-EXP's A1 run (read-only) once its state is completed
#   score:<FAM>:<ARM>:<SEEDS>         D3 at the final checkpoint once every seed's run is completed
#   wait:<path>                       wait until a file exists (e.g. another queue's marker)
# A marker /workspace/crucible6-runs/camv/pilot/logs/done-<job> is written after every finished job.
# Launch PINNED (lead rule, 2026-12-09): taskset outside every wrapper, so the queue, its shells and every timeout
# process stay on the lane:  taskset -c <lane> nohup setsid experiments/camv/queue.sh <cpus> <jobs...>
set -u
CPUS="$1"; shift
C6="$(cd "$(dirname "$0")/../.." && pwd)"
ROOT="${CAMV_ROOT:-/workspace/crucible6-runs/camv/pilot}"
PY=/workspace/venvs/crucible/bin/python
LOGS="$ROOT/logs"; mkdir -p "$LOGS"
N=$(python3 -c "import sys; s=sys.argv[1]; print(sum((int(b)-int(a)+1) if b else 1 for a,_,b in (p.partition('-') for p in s.split(','))))" "$CPUS")
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu PYTHONPATH=src OMP_NUM_THREADS=$N MKL_NUM_THREADS=$N MKL_DYNAMIC=FALSE
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=$N"
cd "$C6"
log() { echo "[$(date -u +%FT%TZ)] queue $CPUS: $*"; }
state_of() { [ -f "$1" ] && python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['status'])" "$1" || echo none; }
for job in "$@"; do
  IFS=: read -r kind a b c d <<< "$job"
  marker="$LOGS/done-${job//[:,\/]/_}"
  [ -f "$marker" ] && { log "skip $job (done)"; continue; }
  case "$kind" in
    train)
      fam=$a; arm=$b; seed=$c; rid="$arm-$fam-s$seed"; st="$ROOT/runs/$fam/$rid/state.json"
      pre=""; [ "$arm" != "ppo_icm" ] && pre="LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4"
      for attempt in 1 2 3; do
        s=$(state_of "$st"); [ "$s" = completed ] && break
        r=""; [ "$s" != none ] && r="--resume"
        log "train $rid ($s) $r"
        taskset -c "$CPUS" env $pre timeout 43200 $PY experiments/camv/camv_pilot.py train --family "$fam" --arm "$arm" \
          --seed "$seed" --cpus "$CPUS" --wall 43200 $r >> "$LOGS/train-$rid.log" 2>&1 < /dev/null
        log "train $rid exit $?"
      done ;;
    exteval)
      arm=$a; seed=$b; st="/workspace/crucible6-runs/exp/phase2/runs/$arm-s$seed/state.json"
      until [ "$(state_of "$st")" = completed ]; do sleep 300; done
      pre=""; [ "$arm" = cam60 ] && pre="LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4"
      log "exteval $arm s$seed"
      taskset -c "$CPUS" env $pre timeout 21600 $PY experiments/camv/camv_pilot.py exteval --arm "$arm" --seed "$seed" \
        >> "$LOGS/exteval-$arm-s$seed.log" 2>&1 < /dev/null
      log "exteval $arm s$seed exit $?" ;;
    score)
      fam=$a; arm=$b; seeds=$c
      for s in ${seeds//,/ }; do
        if [ "$fam" = A1 ] && [ "$arm" != camed ]; then st="/workspace/crucible6-runs/exp/phase2/runs/$arm-s$s/state.json"
        else st="$ROOT/runs/$fam/$arm-$fam-s$s/state.json"; fi
        until [ "$(state_of "$st")" = completed ]; do sleep 300; done
      done
      pre=""; [ "$arm" != ppo_icm ] && pre="LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4"
      log "score $fam $arm $seeds"
      taskset -c "$CPUS" env $pre timeout 28800 $PY experiments/camv/camv_pilot.py score --family "$fam" --arm "$arm" \
        --seeds "$seeds" >> "$LOGS/score-$fam-$arm.log" 2>&1 < /dev/null
      log "score $fam $arm exit $?" ;;
    wait)
      until [ -e "$a" ]; do sleep 120; done ;;
    *) log "unknown job $job"; continue ;;
  esac
  touch "$marker"
done
log "queue finished"
