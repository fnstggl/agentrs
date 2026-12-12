#!/bin/bash
# experiments/swm3/block/m1.sh [name]: the pre-registered measurement (results/swm3/slb/p3x_slb_block_PREREG.md).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE/../../.."
name="${1:-p3x_slb_block_m1}"
KINDS='control.kinds=["constraint","pitfall","map_route","fact","prediction","source_hint","skill"]'
B="R2+l2_block=12+procedures=false+$KINDS"
A=(--scenario banking_l1 --windows 0 --arms R0 R1 "R2B=$B+skills=none" "R2BS=$B+skills_auto=true+skills_thick=true"
   "R2BSn=$B+skills_auto=true+skills_thick=true+snapshot=R2BS+skills=none"
   --learner-thinking --learner-max-tokens 32000 --run-id "$name")
"$HERE/live.sh" "$name" plan "${A[@]}" > "/tmp/${name}_plan.out" 2>&1 || { echo "plan failed"; exit 1; }
learn() {  # <arm> <cap>: a stream stopped by an executor / infrastructure failure is resumed from its checkpoint
    local rc=1
    for attempt in 1 2 3 4 5 6; do
        "$HERE/live.sh" "$name" learn --arm "$1" "${A[@]}" --cap "$2" > "/tmp/${name}_learn_$1_$attempt.out" 2>&1; rc=$?
        [ $rc -eq 0 ] && break
        [ $rc -eq 3 ] && { echo "learn $1: cap reached"; return 3; }
        echo "learn $1 exit $rc: resuming (attempt $attempt)"; sleep 20
    done
    return $rc
}
learn R1 0.15 & p1=$!
learn R2B 0.45 & p2=$!
learn R2BS 0.80 & p3=$!
wait $p1; r1=$?; wait $p2; r2=$?; wait $p3; r3=$?
echo "learn exits: R1=$r1 R2B=$r2 R2BS=$r3"
[ $r1 -eq 0 ] && [ $r2 -eq 0 ] && [ $r3 -eq 0 ] || exit 1
rc=1
for attempt in 1 2 3 4; do
    "$HERE/live.sh" "$name" test "${A[@]}" --cap 0.40 > "/tmp/${name}_test_$attempt.out" 2>&1; rc=$?
    [ $rc -eq 3 ] && { echo "test: cap reached"; exit 3; }
    "$HERE/live.sh" "$name" test "${A[@]}" --cap 0.40 >> "/tmp/${name}_test_$attempt.out" 2>&1; rc=$?   # re-runs rows with status "error"
    [ $rc -eq 0 ] && break
    sleep 20
done
"$HERE/live.sh" "$name" analyze "${A[@]}" > /dev/null
python3 "$HERE/analyze.py" "results/swm3/slb/$name" > "results/swm3/slb/$name/block_report.txt" 2>&1
echo "run $name done (test rc $rc)"
