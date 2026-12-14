#!/bin/bash
# experiments/swm3/gen/finish_b2.sh <code dir>   -- deviation D1 of results/swm3/slb/p3x_slb_gen_PREREG.md
# Resume the cap-stopped banking_l2 streams of R2B and R2BS with raised caps, then (when no other test phase of this
# run is active) run the missing test rows with raised shard caps, 3 shards at a time, and the frozen analysis.
# Arm specs and flags are those of gen/run.sh; the plan sha is unchanged (caps are not part of the plan).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE/../../.."
code="$1"; name=p3x_slb_gen_banking_l2_m1; LIVE="$HERE/../full/live.sh"; OUT="results/swm3/slb/$name"; L="/tmp/${name}_finish"; mkdir -p "$L"
LEDGER="${SWM_COST_LEDGER:-/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl}"
KINDS='control.kinds=["constraint","pitfall","map_route","fact","prediction","source_hint","skill"]'
B="R2+l2_block=12+l2_block_max_turns=8+l2_block_max_tool_calls=30+procedures=false+$KINDS"
A=(--scenario banking_l2 --arms R0 R1 "R2B=$B+skills=none" "R2BS=$B+skills_auto=true+skills_thick=true+rules_guard=true" --learner-thinking --learner-max-tokens 32000 --run-id "$name")
spent() { python3 - "$LEDGER" "$1" <<'PY'
import json, sys
t = 0.0
for line in open(sys.argv[1]):
    if sys.argv[2] in line:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if (r.get("run_id") == sys.argv[2] or (sys.argv[2].endswith("*") and str(r.get("run_id", "")).startswith(sys.argv[2][:-1]))) and r.get("provider") == "deepseek":
            t += float(r.get("cost_usd", 0.0))
print(f"{t:.4f}")
PY
}
tot="$(spent 'p3x_slb_gen_*')"; python3 -c "import sys; sys.exit(0 if float('$tot') + 0 <= 6.95 else 1)" || { echo "over total"; exit 3; }
learn() {  # arm cap
    local rc=1
    for attempt in 1 2 3 4 5 6 7 8 9 10 11 12; do
        "$LIVE" "$code" "$name" learn --arm "$1" "${A[@]}" --cap "$2" > "$L/learn_$1_$attempt.out" 2>&1; rc=$?
        [ $rc -eq 0 ] && break
        s="$(spent "${name}_$1_r1_learn")"
        if [ $rc -eq 3 ] || python3 -c "import sys; sys.exit(0 if float('$s') >= float('$2') else 1)"; then echo "learn $1: cap $2 reached (ledger $s)"; return 3; fi
        [ $rc -eq 9 ] && { echo "learn $1: code snapshot changed"; return 9; }
        echo "learn $1 exit $rc: resuming (attempt $attempt)"; sleep 30
    done
    return $rc
}
shard() {  # shard index, pass name; exit 4 = rows that wait for a window snapshot
    local rc=1
    for attempt in 1 2 3 4; do
        "$LIVE" "$code" "$name" test "${A[@]}" --shard "$1" --nshards 6 --cap 0.32 > "$L/test_$2_$1_$attempt.out" 2>&1; rc=$?
        [ $rc -eq 3 ] && { echo "test shard $1: cap reached"; return 3; }
        "$LIVE" "$code" "$name" test "${A[@]}" --shard "$1" --nshards 6 --cap 0.32 >> "$L/test_$2_$1_$attempt.out" 2>&1; rc=$?
        [ $rc -eq 0 ] && break
        [ $rc -eq 3 ] && { echo "test shard $1: cap reached"; return 3; }
        [ $rc -eq 4 ] && [ "$2" = A ] && return 0
        sleep 20
    done
    return $rc
}
tests() { local bad=0; for grp in "0 1 2" "3 4 5"; do pids=(); for i in $grp; do shard "$i" "$1" & pids+=($!); done
          for p in "${pids[@]}"; do wait "$p" || bad=1; done; done; return $bad; }
pl=""
if ! grep -q "complete" "$OUT/LEARN_DONE" 2>/dev/null; then
    ( learn R2B 1.75 & p1=$!; learn R2BS 1.55 & p2=$!; wait $p1; r1=$?; wait $p2; r2=$?
      echo "finish_b2: learning R2B exit $r1, R2BS exit $r2"; [ $r1 -eq 0 ] && [ $r2 -eq 0 ] ) & pl=$!
fi
tests A; echo "finish_b2: test pass A (rows whose snapshots exist) exit $?"   # while the streams finish
if [ -n "$pl" ]; then
    wait $pl || { echo "finish_b2: learning not complete"; exit 1; }
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) capped=0 complete (deviation D1: R2B and R2BS resumed with raised caps)" >> "$OUT/LEARN_DONE"
fi
vmhome="${SWM_VM_HOME:-/home/$(id -un).guest}"
scripts/vm/run.sh rm -rf -- "$vmhome/swm/runs/slb/$name/systems" < /dev/null && echo "finish_b2: live system roots removed"
tests B; bad=$?
"$LIVE" "$code" "$name" analyze "${A[@]}" > /dev/null 2>&1
python3 "$code/experiments/swm3/full/analyze.py" "s1=$OUT" --out "$OUT/gen_report.json" > "$OUT/gen_report.txt" 2>&1 || echo "analyze failed"
echo "finish_b2: done (tests bad=$bad)"
exit $bad
