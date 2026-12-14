#!/bin/bash
# experiments/swm3/gen/retail2.sh <code dir> learn <R1|R2BS> <cap> | test <cap per shard> <max parallel>
# Deviation D2 of results/swm3/slb/p3x_slb_gen_PREREG.md: retail_l1 with two arms (R1, R2BS), one stream each, all
# windows. Arm spec and flags as in gen/run.sh; 4 test shards; a cap reached inside an episode is recognised from
# the ledger (run.py reports it as exit 5). A budget gate refuses when the p3x_slb_gen_* ledger total plus this
# call's remaining room exceeds 6.95 USD (GEN_TEST_LIMIT=n: only the first n units of each test shard, D3)
# -- minus GEN_RESERVE (what other running run ids may still spend).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE/../../.."
code="$1"; cmd="$2"; name=p3x_slb_gen_retail_l1_m1; LIVE="$HERE/../full/live.sh"; OUT="results/swm3/slb/$name"; L="/tmp/$name"; mkdir -p "$L"
LEDGER="${SWM_COST_LEDGER:-/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl}"
KINDS='control.kinds=["constraint","pitfall","map_route","fact","prediction","source_hint","skill"]'
B="R2+l2_block=12+l2_block_max_turns=8+l2_block_max_tool_calls=30+procedures=false+$KINDS"
A=(--scenario retail_l1 --arms R1 "R2BS=$B+skills_auto=true+skills_thick=true+rules_guard=true" --learner-thinking --learner-max-tokens 32000 --run-id "$name")
spent() { python3 - "$LEDGER" "$1" <<'PY'
import json, sys
t, key = 0.0, sys.argv[2]
for line in open(sys.argv[1]):
    if key.rstrip("*") in line:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        rid = str(r.get("run_id", ""))
        if (rid == key or (key.endswith("*") and rid.startswith(key[:-1]))) and r.get("provider") == "deepseek":
            t += float(r.get("cost_usd", 0.0))
print(f"{t:.4f}")
PY
}
gate() {  # room this call may still spend
    python3 -c "import sys; t,room,res=float('$(spent 'p3x_slb_gen_*')'),float('$1'),float('${GEN_RESERVE:-0}'); print(f'gate: spent {t:.4f} room {room:.4f} reserve {res:.4f}'); sys.exit(0 if t+room+res <= 6.95+1e-9 else 1)" || { echo "retail2: budget gate refused"; exit 3; }
}
case "$cmd" in
learn)
    arm="$3"; cap="$4"; s="$(spent "${name}_${arm}_r1_learn")"
    gate "$(python3 -c "print(max(0.0, $cap - $s))")"
    rc=1
    for attempt in 1 2 3 4 5 6 7 8 9 10 11 12; do
        "$LIVE" "$code" "$name" learn --arm "$arm" "${A[@]}" --cap "$cap" > "$L/learn_${arm}_$attempt.out" 2>&1; rc=$?
        [ $rc -eq 0 ] && break
        s="$(spent "${name}_${arm}_r1_learn")"
        if [ $rc -eq 3 ] || python3 -c "import sys; sys.exit(0 if float('$s') >= float('$cap') else 1)"; then echo "retail2: learn $arm: cap $cap reached (ledger $s)"; exit 3; fi
        [ $rc -eq 9 ] && { echo "retail2: code snapshot changed"; exit 9; }
        echo "retail2: learn $arm exit $rc: resuming (attempt $attempt)"; sleep 30
    done
    echo "retail2: learn $arm exit $rc (ledger $(spent "${name}_${arm}_r1_learn"))"; exit $rc ;;
test)
    tcap="$3"; par="$4"; mode="${5:-final}"   # mode partial: exit 4 (rows waiting for a snapshot) is accepted
    gate "$(python3 -c "print(4 * $tcap)")"
    shard() {
        local rc=1
        for attempt in 1 2 3 4; do
            "$LIVE" "$code" "$name" test "${A[@]}" --shard "$1" --nshards 4 --cap "$tcap" ${GEN_TEST_LIMIT:+--limit $GEN_TEST_LIMIT} > "$L/test_$1_$attempt.out" 2>&1; rc=$?
            [ $rc -eq 3 ] && { echo "retail2: test shard $1: cap reached"; return 3; }
            "$LIVE" "$code" "$name" test "${A[@]}" --shard "$1" --nshards 4 --cap "$tcap" ${GEN_TEST_LIMIT:+--limit $GEN_TEST_LIMIT} >> "$L/test_$1_$attempt.out" 2>&1; rc=$?
            [ $rc -eq 0 ] && break
            [ $rc -eq 3 ] && { echo "retail2: test shard $1: cap reached"; return 3; }
            [ $rc -eq 4 ] && [ "$mode" = partial ] && return 0
            sleep 20
        done
        return $rc
    }
    bad=0; i=0
    while [ $i -lt 4 ]; do
        pids=(); for ((j = 0; j < par && i < 4; j++, i++)); do shard "$i" & pids+=($!); done
        for p in "${pids[@]}"; do wait "$p" || bad=1; done
    done
    "$LIVE" "$code" "$name" analyze "${A[@]}" > /dev/null 2>&1
    python3 "$code/experiments/swm3/full/analyze.py" "s1=$OUT" --out "$OUT/gen_report.json" > "$OUT/gen_report.txt" 2>&1 || echo "analyze failed"
    echo "retail2: tests done (bad=$bad)"; exit $bad ;;
*) echo "usage: retail2.sh <code> learn <arm> <cap> | test <cap per shard> <parallel> [partial]" >&2; exit 2 ;;
esac
