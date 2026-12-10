#!/bin/bash
# Phase 3 disk guard (lead, D6-114): keeps the 15 GB free-disk reserve during the primary training.
#   usage: p3_diskguard.sh <pid file of the queue launchers (one PID per line)>
# Every 120 s: if free disk on /workspace is below 15 GB, every training process started by one of OUR queues (the
# direct children of the recorded queue PIDs; never a pattern match) is paused with SIGSTOP; when free disk is back at
# 16 GB or more they are resumed with SIGCONT. Pausing changes no result (training is deterministic in its transitions;
# only wall-clock accounting grows). Exits, resuming anything it paused, when no recorded queue is alive.
set -u
PIDFILE=$1
LOW=15; HIGH=16
paused=""
ts() { date -u +%FT%TZ; }
echo "[$(ts)] disk guard pid $$ queues $(tr '\n' ' ' < "$PIDFILE") low ${LOW} GB high ${HIGH} GB"
while :; do
  alive=()
  while read -r q; do [[ -n $q ]] && kill -0 "$q" 2>/dev/null && alive+=("$q"); done < "$PIDFILE"
  if (( ${#alive[@]} == 0 )); then
    [[ -n $paused ]] && kill -CONT $paused 2>/dev/null
    echo "[$(ts)] no queue alive; guard exits"; exit 0
  fi
  free=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)
  if [[ -z $paused ]] && (( free < LOW )); then
    kids=""
    for q in "${alive[@]}"; do kids="$kids $(ps -o pid= --ppid "$q" | tr '\n' ' ')"; done
    kids=$(echo $kids)
    if [[ -n $kids ]]; then
      kill -STOP $kids 2>/dev/null; paused=$kids
      echo "[$(ts)] free ${free} GB < ${LOW} GB: PAUSED training pids $paused"
    fi
  elif [[ -n $paused ]] && (( free >= HIGH )); then
    kill -CONT $paused 2>/dev/null
    echo "[$(ts)] free ${free} GB >= ${HIGH} GB: RESUMED pids $paused"; paused=""
  fi
  sleep 120
done
