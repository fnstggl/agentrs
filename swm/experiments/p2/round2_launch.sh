#!/bin/bash
# Round-2 live launcher (PREREG_round2.md). Runs one criterion of round2.py from the frozen snapshot, against the
# track ledger, with the AutomationBench venv. Paid calls are refused in DeepSeek peak hours by the harness guard.
# usage: round2_launch.sh SNAPSHOT_DIR CRIT CAP_USD [more round2.py args, e.g. --workers 8]
set -u
SN=$1; CRIT=$2; CAP=$3; shift 3
OUT=${R2_OUT:-/home/user/agentrs/swm/results/p2_dev/acceptance/round2}  # R2_OUT, R2_LLM=fake: dry checks only
PY=/home/user/swm_ext/venvs/automationbench/bin/python
mkdir -p "$OUT/logs"
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$OUT/logs/launch.log"; }
want=$(awk '$1=="files_sha256"{print $2}' "$SN/SNAPSHOT.txt")
have=$(cd "$SN" && find src experiments tests archaeology -type f -not -path '*/__pycache__/*' | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -d' ' -f1)
if [ "$want" != "$have" ]; then log "refused $CRIT: snapshot files changed ($have != $want)"; exit 2; fi
export SWM_SRC=$SN/src PYTHONPATH=$SN/src SWM_COST_LEDGER=/home/user/agentrs/swm/results/cost_ledger.jsonl
export PYTHONDONTWRITEBYTECODE=1
log "start $CRIT cap $CAP snapshot $SN args $*"
"$PY" "$SN/experiments/p2/round2.py" "$CRIT" --env ab --llm "${R2_LLM:-live}" --cap "$CAP" --total-cap 12.00 --out "$OUT" "$@" \
  > "$OUT/logs/$CRIT.log" 2>&1
log "end $CRIT rc $?"
