#!/bin/bash
# experiments/swm3/block/run_arm.sh <experiment name> <learn cap USD> <test cap USD> <learn arm or -> -- <run.py arguments (arms, slices, flags)...>
# One learning stream (skipped with "-") and the frozen test of every arm in the argument list, with resume on
# infrastructure failures (an executor API error stops the stream; the same command continues it), then the analysis.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
name="$1"; lcap="$2"; tcap="$3"; larm="$4"; shift 5
rc=0
if [ "$larm" != "-" ]; then
    for attempt in 1 2 3 4 5 6; do
        "$HERE/live.sh" "$name" learn --arm "$larm" "$@" --run-id "$name" --cap "$lcap"; rc=$?
        [ $rc -eq 0 ] && break
        [ $rc -eq 3 ] && { echo "learn: cap reached"; exit 3; }
        echo "learn exit $rc: resuming (attempt $attempt)"; sleep 20
    done
    [ $rc -eq 0 ] || exit $rc
fi
for attempt in 1 2 3 4; do
    "$HERE/live.sh" "$name" test "$@" --run-id "$name" --cap "$tcap"; rc=$?
    [ $rc -eq 3 ] && { echo "test: cap reached"; exit 3; }
    "$HERE/live.sh" "$name" test "$@" --run-id "$name" --cap "$tcap"; rc=$?   # rows with status "error" are re-run
    [ $rc -eq 0 ] && break
    sleep 20
done
"$HERE/live.sh" "$name" analyze "$@" --run-id "$name" > /dev/null
echo "run $name done (rc $rc)"
