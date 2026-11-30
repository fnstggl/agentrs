#!/bin/bash
# After a learning arm finishes, start the next matched evaluations on the same GPU (no idle GPUs between phases).
#   sl_chain.sh GPU WAIT_FOR_NAME JOB...     JOB = "eval WORLD ARM [INIT]" (sl_accept.sh arguments after the GPU)
set -u
GPU=$1; WAIT=$2; shift 2
REPO=/workspace/agentrs
ROOT=${SL_ROOT:-$REPO/runs/cam_live/sl/main}
while pgrep -f -- "--name $WAIT --root" >/dev/null; do sleep 30; done
for JOB in "$@"; do
  set -- $JOB
  echo "$(date -u +%FT%TZ) GPU $GPU: start $JOB" >> "$ROOT/chain.log"
  bash $REPO/cam_live/scripts/sl_accept.sh "$1" "$GPU" "$2" "$3" "${4:-}"
  echo "$(date -u +%FT%TZ) GPU $GPU: done $JOB (exit $?)" >> "$ROOT/chain.log"
done
