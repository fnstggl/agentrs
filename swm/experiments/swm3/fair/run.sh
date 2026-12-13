#!/bin/bash
# experiments/swm3/fair/run.sh <code dir> <stream label: s1|s2> <learn arms, e.g. "R1B R2B R1BS R2BS"> <learn caps R1B:0.52,R2B:0.54,...> <test cap per shard>
# One fresh learning stream per named arm on banking_l1 (all 4 windows) and the frozen per-window tests of those arms
# (results/swm3/slb/p3x_slb_fair_PREREG.md). This is experiments/swm3/full/run.sh with runner plumbing changed and
# nothing that reaches a system: (1) at most TWO run.py processes at a time (the VM is shared): the learning
# streams run in pairs in the order given, the tests in 2 shards; (2) a budget gate over the p3x_slb_fair_* ledger
# rows and per-arm learning caps; (3) a learning stream stopped by its CAP does not cancel the test phase (tests of
# the windows whose snapshots exist are run; exit 3); (4) VM memory / disk gates before every phase; (5) VM disk:
# marker <out>/LEARN_DONE after the learning phase, the live system roots <work>/systems are then removed (needed
# only to resume a stream; the window snapshots are copies), and when every test row is ok the final snapshots are
# archived to <out>/systems (run.py archive) and <work> is removed. Arm definitions, model flags, the resume rule
# and the double test pass that re-runs "error" rows are copied unchanged from full/run.sh; live calls go through
# experiments/swm3/full/live.sh (key handling, snapshot check). Only banking_l1 is written in here.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE/../../.."
code="$1"; label="$2"; larms="$3"; lcap="$4"; tcap="$5"
case "$label" in s1|s2) ;; *) echo "fair/run.sh: label must be s1 or s2" >&2; exit 2 ;; esac
name="p3x_slb_fair_$label"; shards=2; windows="0,1,2,3"
LIVE="$HERE/../full/live.sh"
LEDGER="${SWM_COST_LEDGER:-/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl}"
# the launcher files that run must be the frozen ones
for f in experiments/swm3/fair/run.sh experiments/swm3/full/live.sh experiments/swm3/slb/run.py; do
    cmp -s "$f" "$code/$f" || { echo "fair/run.sh: $f differs from the snapshot" >&2; exit 9; }
done
KINDS='control.kinds=["constraint","pitfall","map_route","fact","prediction","source_hint","skill"]'
B="R2+l2_block=12+l2_block_max_turns=8+l2_block_max_tool_calls=30+procedures=false+$KINDS"
spec() { case "$1" in
    R2B) echo "R2B=$B+skills=none" ;;
    R2BS) echo "R2BS=$B+skills_auto=true+skills_thick=true+rules_guard=true" ;;
    R1B) echo "R1B=$B+l2_block_mode=notes+skills=none" ;;
    R1BS) echo "R1BS=$B+l2_block_mode=notes+skills_auto=true+skills_thick=true" ;;
    *) echo "unknown arm $1" >&2; exit 2 ;; esac; }
arms=(); for x in $larms; do s="$(spec "$x")" || exit 2; arms+=("$s"); done
A=(--scenario banking_l1 --windows "$windows" --arms "${arms[@]}" --learner-thinking --learner-max-tokens 32000 --run-id "$name")
capof() { local c; c="$(printf '%s' ",$lcap," | sed -n "s/.*,$1:\([0-9.]*\),.*/\1/p")"
          [ -n "$c" ] || { echo "fair/run.sh: no learn cap for arm $1" >&2; exit 2; }; echo "$c"; }
L="/tmp/${name}"; mkdir -p "$L"; OUT="results/swm3/slb/$name"
vmhome="${SWM_VM_HOME:-/home/$(id -un).guest}"; WORK="$vmhome/swm/runs/slb/$name"
vm() { scripts/vm/run.sh "$@" < /dev/null; }
# ---- budget gate (ledger on the host; DeepSeek rows of p3x_slb_fair_* only)
ids=""; for x in $larms; do c="$(capof "$x")" || exit 2; ids="$ids ${name}_${x}_r1_learn:$c"; done
for ((i = 0; i < shards; i++)); do ids="$ids ${name}_test_s${i}:$tcap"; done
python3 - "$LEDGER" "${FAIR_TOTAL_CAP:-3.97}" $ids <<'PY' || { echo "$name: budget gate refused"; exit 3; }
import json, sys
ledger, total_cap, ids = sys.argv[1], float(sys.argv[2]), dict((s.rsplit(":", 1)[0], float(s.rsplit(":", 1)[1])) for s in sys.argv[3:])
spent, mine = 0.0, {k: 0.0 for k in ids}
for line in open(ledger):
    if "p3x_slb_fair_" not in line:
        continue
    try:
        r = json.loads(line)
    except ValueError:
        continue
    rid = str(r.get("run_id", ""))
    if rid.startswith("p3x_slb_fair_"):
        c = float(r.get("cost_usd", 0.0)); spent += c
        if rid in mine:
            mine[rid] += c
room = sum(max(0.0, ids[k] - mine[k]) for k in ids)
print(f"budget gate: p3x_slb_fair_* spent {spent:.4f}, this run may still spend {room:.4f}, cap {total_cap:.2f}")
sys.exit(0 if spent + room <= total_cap + 1e-9 else 1)
PY
# ---- VM gates: wait (up to 3 h) until MemAvailable >= $1 MB and the root disk has >= $2 MB free
gate() {
    local m d i
    for ((i = 0; i < 90; i++)); do
        read -r m d < <(vm bash -c "echo \$(awk '/MemAvailable/ {print int(\$2/1024)}' /proc/meminfo) \$(df -m --output=avail / | tail -1)")
        echo "$(date -u +%H:%M:%S) $name gate($1,$2): mem available ${m:-?} MB, disk free ${d:-?} MB" | tee -a "$L/vm.log"
        [ "${m:-0}" -ge "$1" ] && [ "${d:-0}" -ge "$2" ] && return 0
        sleep 120
    done
    echo "$name: VM gate not met after 3 h"; return 1
}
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
bad=0; capped=0
if [ -f "$OUT/LEARN_DONE" ]; then
    grep -q "capped=1" "$OUT/LEARN_DONE" && capped=1
    echo "$name: learning phase already ended ($(cat "$OUT/LEARN_DONE"))"
else
    set -- $larms
    while [ $# -gt 0 ]; do
        gate 1000 2600 || exit 1
        pids=(); learn "$1" & pids+=($!)
        if [ $# -gt 1 ]; then learn "$2" & pids+=($!); shift; fi
        shift
        for p in "${pids[@]}"; do wait "$p"; rc=$?; [ $rc -eq 3 ] && capped=1; [ $rc -ne 0 ] && [ $rc -ne 3 ] && bad=1; done
        [ $bad -eq 0 ] || { echo "$name: a learning stream failed"; exit 1; }
    done
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) capped=$capped" > "$OUT/LEARN_DONE"
    echo "$name: learning done (capped=$capped)"
fi
vm rm -rf -- "$WORK/systems" && echo "$name: live system roots removed"
gate 1000 1200 || exit 1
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
if [ $bad -eq 0 ] && [ $capped -eq 0 ]; then
    n_arms=0; for x in $larms; do n_arms=$((n_arms + 1)); done
    ok="$(cat "$OUT"/rows_shard*.jsonl | python3 -c 'import sys, json; print(len({(r["unit"], r["arm"]) for r in map(json.loads, sys.stdin) if r.get("status") == "ok"}))')"
    if [ "$ok" -eq $((178 * n_arms)) ]; then
        vm env PYTHONPATH="$code/src" python "$code/experiments/swm3/slb/run.py" archive --out "$OUT" --work "$WORK" \
            && vm rm -rf -- "$WORK" && echo "$name: $ok ok test rows; final snapshots archived, work directory removed"
    else
        echo "$name: $ok ok test rows of $((178 * n_arms)): work directory kept"
    fi
fi
[ $bad -ne 0 ] && exit 1
[ $capped -ne 0 ] && exit 3
exit 0
