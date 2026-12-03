#!/bin/bash
# CAM Live log sync (operator request 2026-12-03): every 30 minutes, export the recorded logs of the live run named in
# /root/.config/camlive/current_run (and any registered run whose logs changed, e.g. the previous run's final records)
# into cam_live/docs/evidence/live/ (tools/export_live_logs.py) and push them to feat/cam-live. Works in its own sparse
# worktree (/workspace/agentrs-logsync: only the log folder is checked out); reads the run directories only.
utils=/opt/supervisor-scripts/utils
. "${utils}/logging.sh"
. "${utils}/environment.sh"
REPO=/workspace/agentrs
WT=/workspace/agentrs-logsync
EXPORT=$REPO/cam_live/tools/export_live_logs.py
PTR=/root/.config/camlive/current_run
INTERVAL=${CAMLIVE_LOGSYNC_INTERVAL:-1800}
E=cam_live/docs/evidence/live
G=(git -C "$WT" -c user.name=CAM-Live-log-sync -c user.email=noreply@anthropic.com)
echo "$(date -u +%FT%TZ) camlive_logsync started (every ${INTERVAL} s)"
while true; do
  R=$(cat "$PTR" 2>/dev/null)
  if [ -d "$WT/.git" ] || [ -f "$WT/.git" ]; then
    "${G[@]}" fetch -q origin feat/cam-live && "${G[@]}" reset -q --hard origin/feat/cam-live
    out=$(nice -n 10 python3 "$EXPORT" --out "$WT" ${R:+"$R"} 2>&1 | tail -1)
    if [ -n "$("${G[@]}" status --porcelain -- "$E")" ]; then
      "${G[@]}" add -A -- "$E"
      n=$(python3 -c "import json,sys; print(', '.join(f\"{r['run']}: {r.get('files',{}).get('decisions','?')} decisions\" for r in json.loads(sys.argv[1]) if r.get('changed')))" "$out" 2>/dev/null)
      "${G[@]}" commit -q -m "cam live logs: sync $(date -u +%FT%TZ)${n:+ ($n)}" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
      for i in 1 2 3; do
        if "${G[@]}" push -q origin HEAD:feat/cam-live 2>&1; then echo "$(date -u +%FT%TZ) pushed: $n"; break; fi
        "${G[@]}" fetch -q origin feat/cam-live && "${G[@]}" rebase -q origin/feat/cam-live || { "${G[@]}" rebase --abort; break; }
      done
    else
      echo "$(date -u +%FT%TZ) no change"
    fi
    # keep the live checkout's branch current when the new commits only add logs (its sparse checkout leaves the log
    # folder out, so its files do not change); code commits are left for the live session's run transitions
    if git -C "$REPO" fetch -q origin feat/cam-live && [ "$(git -C "$REPO" rev-parse --abbrev-ref HEAD)" = feat/cam-live ] \
       && git -C "$REPO" merge-base --is-ancestor HEAD origin/feat/cam-live \
       && [ -z "$(git -C "$REPO" diff --name-only HEAD origin/feat/cam-live | grep -v "^$E/")" ]; then
      git -C "$REPO" merge -q --ff-only origin/feat/cam-live 2>/dev/null
    fi
  fi
  sleep "$INTERVAL"
done
