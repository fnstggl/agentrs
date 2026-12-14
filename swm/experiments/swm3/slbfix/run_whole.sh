#!/bin/bash
# experiments/swm3/slbfix/run_whole.sh <code dir> <scenario> <name> <R2BS|R0> <streams> <learn cap per stream> <test cap per shard>
# Whole-scenario measurement (p3x_slb_whole_*): ALL windows of one permitted scenario in the official order (no
# --windows is passed: the runner then takes every window), claude-haiku-5-5 as executor and learner
# (run.py --provider anthropic). Arm R2BS is run3.sh's arm with rules_explore=true: <streams> fresh learning streams
# run concurrently, each checkpointing a snapshot at the end of every window; arm R0 (plain agent) has no stream and
# is tested from empty stores. The frozen test runs in TEST_SHARDS shards (default 2); each shard is ONE loop of
# sequential invocations (never two processes with the same shard number on a work directory): an invocation tests
# every window whose snapshot exists (exit 4 = more windows to come), then the loop waits on the snapshot files
# (not on process names) for the next window or for the end of learning. Infrastructure failures (model call
# errors, a failed git call on the mounted path) are resumed: learning from its checkpoint, a test unit by being
# run again; nothing else is re-run. Work directories on the MOUNTED host path (<worktree>/../_runs/<name>). The
# memory watchdog is run3.sh's. Key from the environment (ANTHROPIC_API_KEY), forwarded on ssh's stdin by
# scripts/vm/run.sh; never echoed, never on a command line. No DeepSeek key is forwarded.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE/../../.."
code="$1"; scenario="$2"; name="$3"; armname="$4"; streams="$5"; lcap="$6"; tcap="$7"
case "$scenario" in banking_l2|retail_l1) ;; *) echo "run_whole.sh: scenario not permitted" >&2; exit 2 ;; esac
case "$name" in p3x_slb_whole_*) ;; *) echo "run_whole.sh: name must start with p3x_slb_whole_" >&2; exit 2 ;; esac
[ -n "${ANTHROPIC_API_KEY:-}" ] || { echo "run_whole.sh: ANTHROPIC_API_KEY is not set" >&2; exit 2; }
( cd "$code" && shasum -a 256 -c SHA256SUMS --quiet ) || { echo "run_whole.sh: the code snapshot changed" >&2; exit 9; }
KINDS='control.kinds=["constraint","pitfall","map_route","fact","prediction","source_hint","skill"]'
B="R2+l2_block=12+l2_block_max_turns=8+l2_block_max_tool_calls=30+procedures=false+$KINDS+l2_block_focus=true+l2_block_tokens=1400"
case "$armname" in
    R2BS) arms=("R2BS=$B+skills_auto=true+skills_thick=true+rules_guard=true+rules_explore=true") ;;
    R0)   arms=("R0") ;;
    *) echo "run_whole.sh: arm must be R2BS or R0" >&2; exit 2 ;;
esac
A=(--scenario "$scenario" --arms "${arms[@]}" --provider anthropic --model claude-haiku-5-5
   --learner-thinking --learner-max-tokens 16000 --reps "$streams" --run-id "$name")
shards="${TEST_SHARDS:-2}"
vmhome="${SWM_VM_HOME:-/home/$(id -un).guest}"
export SWM_VM_VENV="${SWM_VM_VENV:-$vmhome/swm/slb-venv}"
ledger="${SWM_COST_LEDGER:-/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl}"
work="$(cd .. && pwd)/_runs/$name"; mkdir -p "$work"
run() { SWM_VM_FORWARD="" scripts/vm/run.sh -e SWM_VM_VENV -e ANTHROPIC_API_KEY -- env SWM_COST_LEDGER="$ledger" \
    PYTHONPATH="$code/src" python "$code/experiments/swm3/slb/run.py" "$@" --out "results/swm3/slb/$name" \
    --work "$work" < /dev/null; }
L="/tmp/${name}"; mkdir -p "$L"; rm -f "$L/learn_done" "$L/all_done"
watchdog() { while sleep 30; do
    scripts/vm/run.sh -- bash -c 'a=$(awk "/MemAvailable/ {print int(\$2/1024)}" /proc/meminfo); if [ "$a" -lt 500 ]; then p=$(pgrep -n -f "run.py learn .*--run-id '"$name"'"); [ -n "$p" ] && kill "$p" && echo "watchdog: ${a} MB available, stopped $p"; fi' < /dev/null >> "$L/watchdog.out" 2>&1
  done; }
run plan "${A[@]}" > "$L/plan.out" 2>&1 || { echo "plan failed"; tail -5 "$L/plan.out"; exit 1; }
watchdog & wd=$!; trap 'kill $wd 2>/dev/null' EXIT
learn() {   # <arm> <rep>
    local rc=1
    for attempt in 1 2 3 4 5 6 7 8 9 10 11 12; do
        run learn --arm "$1" --rep "$2" "${A[@]}" --cap "$lcap" > "$L/learn_$1_r$2_$attempt.out" 2>&1; rc=$?
        [ $rc -eq 0 ] && break
        [ $rc -eq 3 ] && { echo "learn $1 r$2: cap reached"; return 3; }
        grep -q "reached its anthropic cap" "$L/learn_$1_r$2_$attempt.out" && { echo "learn $1 r$2: cap reached (in an episode)"; return 3; }
        echo "learn $1 r$2 exit $rc: resuming (attempt $attempt)"; sleep 15
    done
    return $rc
}
nsnaps() { ls "$work"/snaps/*/w*.json 2>/dev/null | wc -l | tr -d ' '; }
tloop() {   # <shard>: sequential invocations of one shard until every unit is tested
    local s="$1" i=0 fails=0 clean=0 rc was_done before
    while :; do
        i=$((i + 1)); before="$(nsnaps)"; was_done=0; [ -e "$L/learn_done" ] && was_done=1
        run test "${A[@]}" --cap "$tcap" --shard "$s" --nshards "$shards" > "$L/test_s${s}_$i.out" 2>&1; rc=$?
        if [ $rc -eq 0 ]; then      # every unit attempted; two more passes pick up units that ended in an error row
            clean=$((clean + 1)); [ $clean -ge 3 ] && return 0; continue
        fi
        [ $rc -eq 3 ] && { echo "test shard $s: cap reached"; return 3; }
        if [ $rc -eq 4 ]; then      # windows still to come: wait on the snapshot files
            [ $was_done -eq 1 ] && { echo "test shard $s: snapshots missing after learning ended"; return 4; }
            while [ "$(nsnaps)" -le "$before" ] && [ ! -e "$L/learn_done" ]; do sleep 20; done
            continue
        fi
        fails=$((fails + 1)); echo "test shard $s exit $rc (invocation $i)"
        [ $fails -ge 8 ] && return $rc
        sleep 15
    done
}
tp=(); for ((s = 0; s < shards; s++)); do tloop "$s" & tp+=($!); done
if [ "$armname" = R2BS ]; then
    pids=(); for ((r = 1; r <= streams; r++)); do learn R2BS "$r" & pids+=($!); done
    bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
    [ $bad -eq 0 ] || echo "$name: a learning stream did not complete (tests run on the snapshots that exist)"
fi
touch "$L/learn_done"
rc=0; for p in "${tp[@]}"; do wait "$p" || rc=1; done
run analyze "${A[@]}" > "$L/analyze.out" 2>&1
echo "run $name done (test rc=$rc)" | tee "$L/all_done"
