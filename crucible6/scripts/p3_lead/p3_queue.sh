#!/bin/bash
# Phase 3 PRIMARY training queue (G3-P3-A2-elementary-discovery-v1; PHASE3_PREREG_DRAFT 6.7 step 5; lead, D6-114).
# Runs its jobs one after another on its own CPUs, from the dedicated clean worktree at the registration commit.
#   usage: p3_queue.sh <queue name> <cpus> <crucible6 dir of the registration worktree> arm:seed [arm:seed ...]
# Launched detached, itself under taskset on the same CPUs:
#   taskset -c <cpus> setsid nohup bash p3_queue.sh <name> <cpus> <dir> <jobs> > logs/queue-<name>.log 2>&1 < /dev/null &
# A job resumes when its state file exists and has not ended (the driver's resume machinery). A failed attempt is retried
# with --resume at most 3 times in this queue (protocol MAX_FAILED_RESUMES); after that the queue moves on and the
# run waits for the lead (mark-incomplete is lead-only, D6-111). A new job is not started below 16 GB of free disk.
set -u
Q=$1; CPUS=$2; C6=$3; shift 3
ROOT=/workspace/crucible6-runs/p3
PY=/workspace/venvs/crucible/bin/python
LOGS=$ROOT/launch/logs
mkdir -p "$LOGS"
cd "$C6" || exit 1
ts() { date -u +%FT%TZ; }
echo "[$(ts)] queue $Q cpus $CPUS pid $$ commit $(git -C .. rev-parse HEAD) dirty_lines $(git -C .. status --porcelain | wc -l) jobs: $*"
for job in "$@"; do
  IFS=: read -r arm seed <<< "$job"
  run="$arm-s$seed"
  state="$ROOT/runs/$run/state.json"
  fails=0
  for attempt in 1 2 3 4 5 6; do
    extra=""
    if [[ -f $state ]]; then
      st=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['status'])" "$state")
      case $st in
        completed|budget_exhausted) echo "[$(ts)] $run $st"; break ;;
        incomplete) echo "[$(ts)] $run declared incomplete by the lead; skipped"; break ;;
      esac
      extra="--resume"
    fi
    free=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)
    if (( free < 16 )); then
      echo "[$(ts)] free disk ${free} GB < 16 GB: queue $Q stops before $run (resumable)"; exit 3
    fi
    pre=()
    [[ $arm == cam ]] && pre=(LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4)
    echo "[$(ts)] start $run attempt $attempt $extra"
    env -u XLA_FLAGS CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu PYTHONPATH=src OMP_NUM_THREADS=1 MKL_DYNAMIC=FALSE "${pre[@]}" \
      taskset -c "$CPUS" "$PY" experiments/discovery/phase3/phase3_driver.py train --arm "$arm" --seed "$seed" \
      --role primary --cpus "$CPUS" $extra >> "$LOGS/$run.log" 2>&1
    rc=$?
    echo "[$(ts)] $run exit $rc"
    if (( rc != 0 )); then
      fails=$((fails + 1))
      if (( fails >= 3 )); then echo "[$(ts)] $run failed $fails times: NEEDS LEAD (state left as is)"; break; fi
      sleep 30
    fi
  done
done
echo "[$(ts)] queue $Q done"
