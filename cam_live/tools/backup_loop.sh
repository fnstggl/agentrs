#!/bin/bash
# Periodic off-box backup of a live run's learning state as GitHub Release assets (tools/release_backup.py):
# the newest learner checkpoint (weights, optimizer states, aux / calibration state), the learner stores (experience
# store, registries, ledger) and the run's records. Vaults, keys, verifier secrets and browser profiles are excluded;
# every file is scanned for the run's credentials before anything is uploaded; each backup is downloaded again and
# its sha256 checked. Keeps the newest KEEP periodic backups of the run (milestone tags are never deleted).
#
#   backup_loop.sh RUN_DIR [INTERVAL_S=7200] [KEEP=3]        (run it under supervisor or nohup)
set -u
RUN=$(readlink -f "$1"); INTERVAL=${2:-7200}; KEEP=${3:-3}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
NAME=$(basename "$RUN")
WORK=/workspace/agentrs-cache/backup_work; mkdir -p "$WORK"
# a restarted loop (supervisor or container restart) first waits out the interval since this run's newest complete
# backup (2026-12-03: an upload of ~1 GB took ~1 h; an immediate repeat would only add another)
AGE=$(python3 - "$NAME" <<'EOF' 2>/dev/null
import json, sys, time, calendar, urllib.request
name = sys.argv[1]
tok = open("/root/.secrets/github_token").read().strip()
H = {"Authorization": f"Bearer {tok}", "User-Agent": "camlive-backup", "Accept": "application/vnd.github+json"}
rels = json.load(urllib.request.urlopen(urllib.request.Request(
    "https://api.github.com/repos/fnstggl/agentrs/releases?per_page=100", headers=H)))
done = [r for r in rels if r["tag_name"].startswith(f"ckpt-camlive-live-{name}-") and r["assets"]
        and all(a["state"] == "uploaded" for a in r["assets"])]
if done:
    newest = max(calendar.timegm(time.strptime(r["created_at"], "%Y-%m-%dT%H:%M:%SZ")) for r in done)
    print(int(time.time() - newest))
EOF
)
if [ -n "$AGE" ] && [ "$AGE" -lt "$INTERVAL" ]; then
  echo "$(date -u +%FT%TZ) newest complete backup of $NAME is ${AGE} s old; next in $((INTERVAL - AGE)) s"
  sleep $((INTERVAL - AGE))
fi
while true; do
  # staging left by an interrupted backup (killed loop, failed upload): removed after 6 h
  find "$WORK" -maxdepth 1 -mindepth 1 \( -name 'camlive-backup-*' -o -name 'stage-*' \) -mmin +360 -exec rm -rf {} + 2>/dev/null
  # CAM's external account credentials and registry: a local root-only mirror (never uploaded; runtime/carried_accounts)
  PYTHONPATH="$REPO/cam_live/src" python3 -c "import sys; from cam_live.runtime.carried_accounts import mirror; mirror(sys.argv[1])" "$RUN" 2>/dev/null || true
  CK=$(readlink -f "$RUN/checkpoints/LATEST" 2>/dev/null || true)
  [ -n "$CK" ] && [ -d "$CK" ] || CK=$(ls -d "$RUN"/checkpoints/ckpt_* 2>/dev/null | tail -1)
  if [ -z "$CK" ] || [ ! -d "$CK" ]; then          # a run just started: back up its first checkpoint soon
    echo "$(date -u +%FT%TZ) no checkpoint in $RUN yet; retrying in 120 s"; sleep 120; continue
  fi
  if [ -n "$CK" ] && [ -d "$CK" ]; then
    STAGE=$(mktemp -d -p "$WORK" stage-XXXX); D="$STAGE/$NAME"; mkdir -p "$D/checkpoints"
    cp -a "$CK" "$D/checkpoints/" && cp -a "$RUN/learner" "$D/" 2>/dev/null
    for f in "$RUN"/*.jsonl "$RUN"/*.json "$RUN"/journal.md "$RUN"/task.yaml; do [ -f "$f" ] && cp -a "$f" "$D/"; done
    [ -d "$RUN/init" ] && cp -a "$RUN/init/source.json" "$D/" 2>/dev/null
    LABEL="live-$NAME-$(date -u +%Y%m%dT%H%M%SZ)"
    if python3 "$REPO/cam_live/tools/release_backup.py" --label "$LABEL" --verify --work "$WORK" \
        --note "CAM Live periodic backup of $NAME ($(basename "$CK")): learner checkpoint, learner stores, run records" \
        "$D"; then echo "$(date -u +%FT%TZ) backed up $LABEL"; OK=1; else echo "$(date -u +%FT%TZ) backup FAILED for $NAME"; OK=0; fi
    rm -rf "$STAGE"
    # rotate: keep the newest KEEP COMPLETE periodic backups of this run; a failed attempt's release (no assets, or
    # assets not all uploaded) is deleted, never counted (2026-12-03: an upload timed out, its empty release counted as
    # one of the newest three and a complete backup was rotated out)
    python3 - "$NAME" "$KEEP" "$OK" <<'EOF'
import json, sys, urllib.request
name, keep, ok = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "1"
tok = open("/root/.secrets/github_token").read().strip()
H = {"Authorization": f"Bearer {tok}", "User-Agent": "camlive-backup", "Accept": "application/vnd.github+json"}
api = "https://api.github.com/repos/fnstggl/agentrs"
rels = json.load(urllib.request.urlopen(urllib.request.Request(f"{api}/releases?per_page=100", headers=H)))
mine = sorted([r for r in rels if r["tag_name"].startswith(f"ckpt-camlive-live-{name}-")], key=lambda r: r["tag_name"])
complete = [r for r in mine if r["assets"] and all(a["state"] == "uploaded" for a in r["assets"])]
broken = [r for r in mine if r not in complete]
for r in broken + (complete[:-keep] if ok else []):
    urllib.request.urlopen(urllib.request.Request(f"{api}/releases/{r['id']}", method="DELETE", headers=H))
    urllib.request.urlopen(urllib.request.Request(f"{api}/git/refs/tags/{r['tag_name']}", method="DELETE", headers=H))
    print("rotated out", r["tag_name"])
EOF
  fi
  [ -f "$RUN/state.json" ] && grep -q '"status": *"\(stopped\|finished\|exhausted\)"' "$RUN/state.json" && \
      { echo "run ended; final backup done"; exit 0; }
  sleep "$INTERVAL"
done
