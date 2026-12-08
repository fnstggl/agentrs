#!/bin/bash
# REPRO-2 job runner.  Lane (coordinator, 21:43 UTC): CPUs 100-101, at most 2 concurrent processes, 1 thread each.
# Usage: bash run_queue.sh <jobfile> [parallelism<=2].  Lines of <jobfile> are shell commands.  A job whose exact line
# is in <jobfile>.done is skipped (resumable); every finish (rc, seconds) is appended to <jobfile>.log.
# At most two runners with parallelism 1 each (or one with 2) so that the lane limit of 2 processes holds.
JOBS=$1; PAR=${2:-2}; [ "$PAR" -gt 2 ] && PAR=2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
touch "$JOBS.done"
grep -v '^#' "$JOBS" | grep -v '^$' | while read -r line; do grep -qxF "$line" "$JOBS.done" || echo "$line"; done | \
  xargs -P "$PAR" -I{} bash -c 'start=$(date +%s); taskset -c 100-101 bash -c "{}"; rc=$?; echo "[$(date +%H:%M:%S)] rc=$rc $(( $(date +%s)-start ))s :: {}" >> '"$JOBS"'.log; [ $rc -eq 0 ] && echo "{}" >> '"$JOBS"'.done'
