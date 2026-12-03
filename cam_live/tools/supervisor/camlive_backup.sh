#!/bin/bash
# CAM Live off-box backups under supervisor (2026-12-03): runs tools/backup_loop.sh (every 2 h, newest 3 kept) for the
# live run named in /root/.config/camlive/current_run; when that run has ended (final backup done) it waits for the
# pointer to name a new run. Survives container restarts.
utils=/opt/supervisor-scripts/utils
. "${utils}/logging.sh"
. "${utils}/environment.sh"
REPO=/workspace/agentrs
PTR=/root/.config/camlive/current_run
echo "$(date -u +%FT%TZ) camlive_backup started"
while true; do
  R=$(cat "$PTR" 2>/dev/null)
  if [ -n "$R" ] && [ -d "$R" ]; then
    echo "$(date -u +%FT%TZ) backing up $R"
    (cd "$REPO" && bash cam_live/tools/backup_loop.sh "$R" 7200 3 >> "$R.backup.log" 2>&1)
    echo "$(date -u +%FT%TZ) backup loop for $R ended"
    while [ "$(cat "$PTR" 2>/dev/null)" = "$R" ]; do sleep 300; done
  else
    sleep 120
  fi
done
