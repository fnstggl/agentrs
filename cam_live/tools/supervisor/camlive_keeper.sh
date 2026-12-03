#!/bin/bash
# CAM Live keeper (2026-12-03, after the container stop of 02:34-06:00 UTC killed live run 10 and its backups).
# Keeps the live run named in /root/.config/camlive/current_run alive across container restarts: if its status is
# "running" but no runtime process has been alive for 3 consecutive checks (one a minute), it is resumed with
# `cam-live resume` (which restores the run's complete persistent state). A run that ended (stopped, exhausted,
# finished) or is paused is left alone. It never starts a new run and never changes the pointer.
utils=/opt/supervisor-scripts/utils
. "${utils}/logging.sh"
. "${utils}/environment.sh"
REPO=/workspace/agentrs
PY=$REPO/.venv_ornith/bin/python
export PYTHONPATH=$REPO/cam_live/src HF_HUB_OFFLINE=1 HF_HOME=/workspace/agentrs-cache/hf_home CUDA_VISIBLE_DEVICES=0,1
PTR=/root/.config/camlive/current_run
dead=0
echo "$(date -u +%FT%TZ) camlive_keeper started"
while true; do
  R=$(cat "$PTR" 2>/dev/null)
  if [ -n "$R" ] && [ -f "$R/state.json" ]; then
    line=$(cd "$REPO" && $PY -m cam_live.runtime.cli status --run-dir "$R" 2>/dev/null | grep '^status:')
    word=$(echo "$line" | awk '{print $2}')
    if [ "$word" = "running" ] && echo "$line" | grep -q "process not running"; then
      dead=$((dead + 1))
    else
      dead=0
    fi
    if [ "$dead" -ge 3 ]; then
      echo "$(date -u +%FT%TZ) $R: '$line' -> cam-live resume"
      # the run's processes inherit the CPUs reserved for the live run (camlive_cpuguard --print-reserved)
      RES=$(python3 /opt/supervisor-scripts/camlive_cpuguard.py --print-reserved 2>/dev/null)
      (cd "$REPO" && ${RES:+taskset -c "$RES"} $PY -m cam_live.runtime.cli resume --run-dir "$R" 2>&1 | tail -8)
      dead=0
      sleep 600
    fi
  fi
  sleep 60
done
