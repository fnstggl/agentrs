#!/bin/bash
# NEO round-3 launcher (PREREG_neo_ab_dev.md §3). Runs one harness.py command from a frozen snapshot, with the
# AutomationBench venv, the pinned track ledger and the committed pre-registration. Pattern: round2_launch.sh.
#
# It refuses (exit 2, logged) unless:
#   1. the snapshot's files hash equals the one in its SNAPSHOT.txt, and the snapshot holds the neo_ab harness;
#   2. the pre-registration's working copy, its HEAD copy and the snapshot's copy all hash to PREREG_SHA256;
#   3. the pre-registration is final (no "[LEAD", "(DRAFT)" or blank "__________" left) and names the snapshot's
#      partition sha256.
# The harness then checks again on every live command: pinned ledger, off-peak hours, require_prereg; and while
# running it enforces the per-command cap (CAP_USD) and the total cap over all p2neo_live_* run ids.
#
# usage: launch_neo_ab.sh SNAPSHOT_DIR PREREG_SHA256 CMD CAP_USD [harness args, e.g. --build swm_pro_1x]
#   CMD: learn | baseline | import-round2 | variance-check | test | report | plan | heldout
# env:   NEO_LLM=fake (dry checks, $0; default live), NEO_OUT (default results/p2_dev/neo_ab when live,
#        /home/user/swm_ext/neo_ab_dry when fake), NEO_TOTAL_CAP (default 25.00), NEO_REPO (default /home/user/agentrs),
#        NEO_PY (default the AutomationBench venv's python).
set -u
if [ $# -lt 4 ]; then
  echo "usage: $0 SNAPSHOT_DIR PREREG_SHA256 CMD CAP_USD [harness args]" >&2
  exit 2
fi
SN=$1; WANT=$2; CMD=$3; CAP=$4; shift 4
REPO=${NEO_REPO:-/home/user/agentrs}
TRACK=$REPO/swm
REL=swm/experiments/p2/neo_ab/PREREG_neo_ab_dev.md
PREREG=$REPO/$REL
LLM=${NEO_LLM:-live}
if [ "$LLM" = live ]; then OUT=${NEO_OUT:-$TRACK/results/p2_dev/neo_ab}; else OUT=${NEO_OUT:-/home/user/swm_ext/neo_ab_dry}; fi
PY=${NEO_PY:-/home/user/swm_ext/venvs/automationbench/bin/python}
mkdir -p "$OUT/logs"
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$OUT/logs/launch.log"; }
refuse() { log "refused $CMD: $*"; echo "refused: $*" >&2; exit 2; }

case "$CMD" in learn|baseline|import-round2|variance-check|test|report|plan|heldout) ;; *) refuse "unknown command" ;; esac
case "$LLM" in live|fake) ;; *) refuse "NEO_LLM must be live or fake" ;; esac
[[ "$WANT" =~ ^[0-9a-f]{64}$ ]] || refuse "PREREG_SHA256 must be 64 lowercase hex characters"
[[ "$CAP" =~ ^[0-9]+(\.[0-9]+)?$ ]] || refuse "CAP_USD must be a number"

# 1. snapshot integrity
[ -f "$SN/SNAPSHOT.txt" ] || refuse "no SNAPSHOT.txt in $SN"
want_files=$(awk '$1=="files_sha256"{print $2}' "$SN/SNAPSHOT.txt")
have_files=$(cd "$SN" && find src experiments tests archaeology -type f -not -path '*/__pycache__/*' 2>/dev/null \
  | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -d' ' -f1)
[ -n "$want_files" ] && [ "$want_files" = "$have_files" ] || refuse "snapshot files changed ($have_files != $want_files)"
H=$SN/experiments/p2/neo_ab
[ -f "$H/harness.py" ] && [ -f "$H/partition.json" ] || refuse "the snapshot has no neo_ab harness and partition"

# 2. pre-registration: the working copy, the committed copy (HEAD) and the snapshot's copy
[ -f "$PREREG" ] || refuse "no pre-registration at $PREREG"
git -C "$REPO" cat-file -e "HEAD:$REL" 2>/dev/null || refuse "the pre-registration is not committed at HEAD"
work=$(sha256sum "$PREREG" | cut -d' ' -f1)
head=$(git -C "$REPO" show "HEAD:$REL" | sha256sum | cut -d' ' -f1)
snap=$( [ -f "$H/PREREG_neo_ab_dev.md" ] && sha256sum "$H/PREREG_neo_ab_dev.md" | cut -d' ' -f1)
[ "$work" = "$WANT" ] || refuse "the pre-registration hashes to $work, not $WANT"
[ "$head" = "$WANT" ] || refuse "the committed pre-registration (HEAD) hashes to $head, not $WANT"
[ "$snap" = "$WANT" ] || refuse "the snapshot's pre-registration hashes to ${snap:-nothing}, not $WANT"

# 3. it is final (no unresolved [LEAD] item or blank) and names the snapshot's partition
if grep -qF -e '[LEAD' -e '__________' -e '(DRAFT)' "$PREREG"; then refuse "the pre-registration is still a draft"; fi
psha=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["sha256"])' "$H/partition.json") \
  || refuse "cannot read the snapshot's partition"
grep -qF "$psha" "$PREREG" || refuse "the pre-registration does not name the partition sha256 $psha"

LEDGER=$TRACK/results/cost_ledger.jsonl
if [ "$LLM" = live ]; then [ -f "$LEDGER" ] || refuse "no ledger at $LEDGER"; fi
export SWM_SRC=$SN/src PYTHONPATH=$SN/src SWM_COST_LEDGER=$LEDGER PYTHONDONTWRITEBYTECODE=1
stamp=$(date -u +%Y%m%dT%H%M%SZ)
log "start $CMD llm $LLM cap $CAP snapshot $SN prereg $WANT partition $psha args $*"
"$PY" "$H/harness.py" "$CMD" --env ab --llm "$LLM" --cap "$CAP" --total-cap "${NEO_TOTAL_CAP:-25.00}" --out "$OUT" \
  --prereg "$PREREG" --prereg-sha256 "$WANT" "$@" > "$OUT/logs/${CMD}_${stamp}_$$.log" 2>&1
rc=$?
log "end $CMD rc $rc log ${CMD}_${stamp}_$$.log"
exit $rc
