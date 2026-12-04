#!/bin/bash
# LCL re-validation (2026-12-03): disk watchdog for the GPU runs. Every 60 s; if /workspace falls below FLOOR GB
# (default 30: the live run pauses at 20 GB and needs headroom for its checkpoints and backups), stop the
# re-validation's chain / tail scripts and their ServiceLab / probe process (every run is resumable per objective).
#   sl_reval_watchdog.sh [FLOOR_GB]
FLOOR=${1:-30}
LOG=${SL_REVAL_ROOT:-/workspace/agentrs-lclreval-runs}/chain_gpu${SL_GPU:-2}.log
while true; do
  free=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)
  if [ "$free" -lt "$FLOOR" ]; then
    echo "$(date -u +%FT%TZ) watchdog: /workspace ${free} GB free (< ${FLOOR}): stopping the re-validation runs" >> "$LOG"
    pkill -f "sl_reval_chain2?\.sh" ; pkill -f "sl_reval_tail\.sh" ; pkill -f "sl_reval_probe.sh"
    pkill -f "cam_live.eval.servicelab run --name .* --root /workspace/agentrs-lclreval-runs"
    pkill -f "lcl_generation_probe.py .*agentrs-lclreval-runs"
    exit 0
  fi
  pgrep -f "sl_reval_(chain2?|tail)\.sh" > /dev/null || { sleep 300; pgrep -f "sl_reval_(chain2?|tail)\.sh" > /dev/null || exit 0; }
  sleep 60
done
