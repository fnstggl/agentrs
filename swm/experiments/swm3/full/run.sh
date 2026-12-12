#!/bin/bash
# experiments/swm3/full/run.sh <code dir> <name> <windows, e.g. 0,1,2,3> <test shards> <arm names to learn, e.g. "R1B R2B R2BS"> <test arm names, e.g. "R0 R1B R2B R2BS"> [learn cap] [test cap per shard]
# Arms: R0 R1 R2B R2BS R2BSn R1B R1BS R2BM R2BMn R2BSM (definitions in spec() below).
# One measurement directory: the learning streams of the named arms in parallel (each resumed from its checkpoint
# on an executor / infrastructure failure), then the frozen per-window tests of the test arms in <test shards>
# parallel shards (rows with status "error" are re-run), then run.py analyze. The arm DEFINITIONS are fixed here.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE/../../.."
code="$1"; name="$2"; windows="$3"; shards="$4"; larms="$5"; tarms="$6"; lcap="${7:-0.90}"; tcap="${8:-0.25}"
KINDS='control.kinds=["constraint","pitfall","map_route","fact","prediction","source_hint","skill"]'
B="R2+l2_block=12+l2_block_max_turns=8+l2_block_max_tool_calls=30+procedures=false+$KINDS"
spec() { case "$1" in
    R0) echo "R0" ;; R1) echo "R1" ;;
    R2B) echo "R2B=$B+skills=none" ;;
    R2BS) echo "R2BS=$B+skills_auto=true+skills_thick=true+rules_guard=true" ;;
    R2BSn) echo "R2BSn=$B+skills_auto=true+skills_thick=true+rules_guard=true+snapshot=R2BS+skills=none" ;;
    # the fair notes baseline (audit-3 F1): the block learner's model, settings, block size, flush and material; ONE
    # tool notes_write(text) replacing a free-text document of <= 900 tokens, shown at turn 0 under the same header;
    # no machine check, no recheck, no guard. Executor as R2B (R1B) / as R2BS without the guard (R1BS).
    R1B) echo "R1B=$B+l2_block_mode=notes+skills=none" ;;
    R1BS) echo "R1BS=$B+l2_block_mode=notes+skills_auto=true+skills_thick=true" ;;
    # the structural map's two interfaces (swm3/map; both flags default off, so the arms above are unchanged):
    # R2BM = R2B + the task-start map briefing (turn 0, gated, <= 250 tokens; swm2.smap.briefing);
    # R2BMn = the SAME learned system (R2BM's window snapshots) tested with the briefing not served (paired);
    # R2BSM = R2BS + the briefing + gather skills compiled with the map (swm2.skills.compile.mine_gather(smap=)).
    R2BM) echo "R2BM=$B+skills=none+smap_brief=true" ;;
    R2BMn) echo "R2BMn=$B+skills=none+snapshot=R2BM" ;;
    R2BSM) echo "R2BSM=$B+skills_auto=true+skills_thick=true+rules_guard=true+smap_brief=true+skills_map_compile=true" ;;
    *) echo "unknown arm $1" >&2; exit 2 ;; esac; }
arms=(); for x in $tarms; do arms+=("$(spec "$x")"); done
A=(--scenario banking_l1 --windows "$windows" --arms "${arms[@]}" --learner-thinking --learner-max-tokens 32000 --run-id "$name")
L="/tmp/${name}"; mkdir -p "$L"
"$HERE/live.sh" "$code" "$name" plan "${A[@]}" > "$L/plan.out" 2>&1 || { echo "plan failed"; tail -5 "$L/plan.out"; exit 1; }
learn() {
    local rc=1
    for attempt in 1 2 3 4 5 6 7 8; do
        "$HERE/live.sh" "$code" "$name" learn --arm "$1" "${A[@]}" --cap "$lcap" > "$L/learn_$1_$attempt.out" 2>&1; rc=$?
        [ $rc -eq 0 ] && break
        [ $rc -eq 3 ] && { echo "learn $1: cap reached"; return 3; }
        [ $rc -eq 9 ] && { echo "learn $1: code snapshot changed"; return 9; }
        echo "learn $1 exit $rc: resuming (attempt $attempt)"; sleep 20
    done
    return $rc
}
pids=(); for x in $larms; do learn "$x" & pids+=($!); done
bad=0; for p in "${pids[@]+"${pids[@]}"}"; do wait "$p" || bad=1; done
[ $bad -eq 0 ] || { echo "a learning stream failed"; exit 1; }
echo "$name: learning done"
shard() {
    local rc=1
    for attempt in 1 2 3 4; do
        "$HERE/live.sh" "$code" "$name" test "${A[@]}" --shard "$1" --nshards "$shards" --cap "$tcap" > "$L/test_$1_$attempt.out" 2>&1; rc=$?
        [ $rc -eq 3 ] && { echo "test shard $1: cap reached"; return 3; }
        "$HERE/live.sh" "$code" "$name" test "${A[@]}" --shard "$1" --nshards "$shards" --cap "$tcap" >> "$L/test_$1_$attempt.out" 2>&1; rc=$?
        [ $rc -eq 0 ] && break
        sleep 20
    done
    return $rc
}
pids=(); for ((i = 0; i < shards; i++)); do shard "$i" & pids+=($!); done
bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
"$HERE/live.sh" "$code" "$name" analyze "${A[@]}" > /dev/null 2>&1
echo "run $name done (tests bad=$bad)"
exit $bad
