#!/bin/bash
# experiments/swm3/policy/dev.sh <experiment name>: one development run of the R2P arm alone (learn, test, analysis).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE/../../.."
name="$1"; A=(--scenario banking_l1 --windows 0 --no-skills --arms "R2P=R2+policy_learning=true" --run-id "$name")
"$HERE/live.sh" "$name" learn --arm R2P "${A[@]}" --cap 0.45 > "/tmp/${name}_learn.out" 2>&1 || { echo "learn exit $?"; exit 1; }
"$HERE/live.sh" "$name" test "${A[@]}" --cap 0.2 > "/tmp/${name}_test.out" 2>&1 || { echo "test exit $?"; exit 1; }
"$HERE/export.sh" "$name" > /dev/null 2>&1
python3 "$HERE/analyze.py" "results/swm3/slb/$name" > "results/swm3/slb/$name/policy_analysis.out" 2>&1
echo done
