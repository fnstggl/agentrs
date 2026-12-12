#!/bin/bash
# experiments/swm3/gen/run.sh <code dir> <scenario> <name> <test shards> <arm names to learn> <test arm names> <learn caps: one number or R1:0.70,R2B:1.00,...> <test cap per shard>
# Generalisation test of the frozen p3x_slb_full configuration on another permitted scenario
# (results/swm3/slb/p3x_slb_gen_PREREG.md). This is experiments/swm3/full/run.sh with three differences, none of
# which reaches the system: (1) the scenario is an argument (full/run.sh has banking_l1 written in); (2) --windows
# is not passed, so run.py takes every window of the scenario in the official order; (3) a budget gate before
# anything is started: the ledger total of all p3x_slb_gen_* run ids plus what this run's ids may still spend under
# their caps must not exceed GEN_TOTAL_CAP (default 6.95 of the 7.00 USD task cap; the caps are checked every 10
# calls, so a run id can pass its cap by a few calls). Also (4): a learning stream stopped by its CAP does not
# cancel the test phase -- the tests of the windows whose snapshots exist are run (run.py leaves the others) and the
# script exits 3; any other failure exits 1 as before. (5) VM disk: when the learning phase has ended, the marker
# <out>/LEARN_DONE is written and a later call skips the phase; with GEN_DROP_SYSTEMS=1 the live system roots
# <work>/systems/* (needed only to resume a stream; the last window snapshot is a copy of them and their evidence
# is exported to <out> by run.py) are then removed to make room for the per-test copies. Arm definitions, model flags, resume and re-run rules are
# copied unchanged; live calls go through experiments/swm3/full/live.sh (key handling, snapshot check).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE/../../.."
code="$1"; scenario="$2"; name="$3"; shards="$4"; larms="$5"; tarms="$6"; lcap="$7"; tcap="$8"
LIVE="$HERE/../full/live.sh"
case "$scenario" in banking_l2|retail_l1) ;; *) echo "gen/run.sh: scenario must be banking_l2 or retail_l1" >&2; exit 2 ;; esac
case "$name" in p3x_slb_gen_"$scenario"_*) ;; *) echo "gen/run.sh: name must start with p3x_slb_gen_${scenario}_" >&2; exit 2 ;; esac
KINDS='control.kinds=["constraint","pitfall","map_route","fact","prediction","source_hint","skill"]'
B="R2+l2_block=12+l2_block_max_turns=8+l2_block_max_tool_calls=30+procedures=false+$KINDS"
spec() { case "$1" in
    R0) echo "R0" ;; R1) echo "R1" ;;
    R2B) echo "R2B=$B+skills=none" ;;
    R2BS) echo "R2BS=$B+skills_auto=true+skills_thick=true+rules_guard=true" ;;
    R2BSn) echo "R2BSn=$B+skills_auto=true+skills_thick=true+rules_guard=true+snapshot=R2BS+skills=none" ;;
    *) echo "unknown arm $1" >&2; exit 2 ;; esac; }
arms=(); for x in $tarms; do arms+=("$(spec "$x")"); done
A=(--scenario "$scenario" --arms "${arms[@]}" --learner-thinking --learner-max-tokens 32000 --run-id "$name")
# ---- budget gate (ledger on the host; DeepSeek rows of p3x_slb_gen_* only)
capof() { local c; case "$lcap" in *:*) c="$(printf '%s' ",$lcap," | sed -n "s/.*,$1:\([0-9.]*\),.*/\1/p")" ;; *) c="$lcap" ;; esac
          [ -n "$c" ] || { echo "gen/run.sh: no learn cap for arm $1" >&2; exit 2; }; echo "$c"; }
ids=""; for x in $larms; do c="$(capof "$x")" || exit 2; ids="$ids ${name}_${x}_r1_learn:$c"; done
for ((i = 0; i < shards; i++)); do ids="$ids ${name}_test_s${i}:$tcap"; done
python3 - "${SWM_COST_LEDGER:-/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl}" "${GEN_TOTAL_CAP:-6.95}" $ids <<'PY' || { echo "$name: budget gate refused"; exit 3; }
import json, sys
ledger, total_cap, ids = sys.argv[1], float(sys.argv[2]), dict((s.rsplit(":", 1)[0], float(s.rsplit(":", 1)[1])) for s in sys.argv[3:])
spent, mine = 0.0, {k: 0.0 for k in ids}
for line in open(ledger):
    if "p3x_slb_gen_" not in line:
        continue
    try:
        r = json.loads(line)
    except ValueError:
        continue
    rid = str(r.get("run_id", ""))
    if rid.startswith("p3x_slb_gen_") and r.get("provider") == "deepseek":
        c = float(r.get("cost_usd", 0.0)); spent += c
        if rid in mine:
            mine[rid] += c
room = sum(max(0.0, ids[k] - mine[k]) for k in ids)
print(f"budget gate: p3x_slb_gen_* spent {spent:.4f}, this run may still spend {room:.4f}, cap {total_cap:.2f}")
sys.exit(0 if spent + room <= total_cap + 1e-9 else 1)
PY
L="/tmp/${name}"; mkdir -p "$L"
"$LIVE" "$code" "$name" plan "${A[@]}" > "$L/plan.out" 2>&1 || { echo "plan failed"; tail -5 "$L/plan.out"; exit 1; }
learn() {
    local rc=1
    for attempt in 1 2 3 4 5 6 7 8; do
        "$LIVE" "$code" "$name" learn --arm "$1" "${A[@]}" --cap "$(capof "$1")" > "$L/learn_$1_$attempt.out" 2>&1; rc=$?
        [ $rc -eq 0 ] && break
        [ $rc -eq 3 ] && { echo "learn $1: cap reached"; return 3; }
        [ $rc -eq 9 ] && { echo "learn $1: code snapshot changed"; return 9; }
        echo "learn $1 exit $rc: resuming (attempt $attempt)"; sleep 20
    done
    return $rc
}
OUT="results/swm3/slb/$name"; bad=0; capped=0
if [ -f "$OUT/LEARN_DONE" ]; then
    grep -q "capped=1" "$OUT/LEARN_DONE" && capped=1
    echo "$name: learning phase already ended ($(cat "$OUT/LEARN_DONE"))"
else
    pids=(); for x in $larms; do learn "$x" & pids+=($!); done
    for p in "${pids[@]+"${pids[@]}"}"; do wait "$p"; rc=$?; [ $rc -eq 3 ] && capped=1; [ $rc -ne 0 ] && [ $rc -ne 3 ] && bad=1; done
    [ $bad -eq 0 ] || { echo "$name: a learning stream failed"; exit 1; }
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) capped=$capped" > "$OUT/LEARN_DONE"
    echo "$name: learning done (capped=$capped)"
fi
if [ "${GEN_DROP_SYSTEMS:-0}" = 1 ]; then
    vmhome="${SWM_VM_HOME:-/home/$(id -un).guest}"
    scripts/vm/run.sh rm -rf -- "$vmhome/swm/runs/slb/$name/systems" < /dev/null && echo "$name: live system roots removed"
fi
shard() {
    local rc=1
    for attempt in 1 2 3 4; do
        "$LIVE" "$code" "$name" test "${A[@]}" --shard "$1" --nshards "$shards" --cap "$tcap" > "$L/test_$1_$attempt.out" 2>&1; rc=$?
        [ $rc -eq 3 ] && { echo "test shard $1: cap reached"; return 3; }
        "$LIVE" "$code" "$name" test "${A[@]}" --shard "$1" --nshards "$shards" --cap "$tcap" >> "$L/test_$1_$attempt.out" 2>&1; rc=$?
        [ $rc -eq 0 ] && break
        [ $rc -eq 3 ] && { echo "test shard $1: cap reached"; return 3; }
        [ $rc -eq 4 ] && [ $capped -eq 1 ] && break   # units of windows a capped stream never reached
        sleep 20
    done
    return $rc
}
pids=(); for ((i = 0; i < shards; i++)); do shard "$i" & pids+=($!); done
bad=0
for p in "${pids[@]}"; do wait "$p"; rc=$?; [ $rc -eq 3 ] && capped=1; [ $rc -eq 4 ] && [ $capped -eq 1 ] && rc=0; [ $rc -ne 0 ] && [ $rc -ne 3 ] && bad=1; done
"$LIVE" "$code" "$name" analyze "${A[@]}" > /dev/null 2>&1
echo "run $name done (tests bad=$bad capped=$capped)"
[ $bad -ne 0 ] && exit 1
[ $capped -ne 0 ] && exit 3
exit 0
