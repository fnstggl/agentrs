#!/bin/bash
# (frozen source tree; see live_frozen.sh) One thick-skills run end to end: learn (arm S), frozen test (arms S and N on S's snapshot), analysis, curve.
#
#   run_all.sh <name> <serving-per-window (0 = all)> <test-per-window (0 = all)> <learn cap USD> <test cap USD>
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
name="$1"; sv="$2"; te="$3"; lcap="$4"; tcap="$5"
THICK="R2+skills_auto=true+skills_thick=true"
common=(--arms "S=$THICK" "N=$THICK+snapshot=S+skills=none" --scenario banking_l1 --windows 0 --run-id "$name")
[ "$sv" != "0" ] && common+=(--serving-per-window "$sv")
[ "$te" != "0" ] && common+=(--test-per-window "$te")
for attempt in 1 2 3 4 5 6; do          # an executor / infrastructure failure stops the stream: resume re-runs it
    "$HERE/live_frozen.sh" "$name" learn --arm S "${common[@]}" --cap "$lcap"; rc=$?
    [ $rc -eq 0 ] && break
    [ $rc -eq 3 ] && { echo "learn: cap reached"; exit 3; }
    echo "learn exit $rc: resuming (attempt $attempt)"; sleep 20
done
[ $rc -eq 0 ] || exit $rc
for attempt in 1 2 3 4; do
    "$HERE/live_frozen.sh" "$name" test "${common[@]}" --cap "$tcap"; rc=$?
    [ $rc -eq 3 ] && { echo "test: cap reached"; exit 3; }
    # rows with status "error" (an executor call failed) are re-run by a second pass
    "$HERE/live_frozen.sh" "$name" test "${common[@]}" --cap "$tcap"; rc=$?
    [ $rc -eq 0 ] && break
    sleep 20
done
"$HERE/live_frozen.sh" "$name" analyze "${common[@]}" > /dev/null
"$HERE/live_frozen.sh" "$name" skills --block 12 "${common[@]}" > "/Users/beckettzahedi/Projects/agentrs-swm3/swm/results/swm3/slb/$name/skills_curve.txt"
echo "run $name done"
