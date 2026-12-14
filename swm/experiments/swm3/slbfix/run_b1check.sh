#!/bin/bash
# experiments/swm3/slbfix/run_b1check.sh <code dir> <name> <streams> <learn cap per stream> <test cap per shard>
# Add-on to p3x_slb_whole_*: banking_l1 window 0, claude-haiku-5-5 as executor and learner, the CURRENT frozen code
# with two arms: R2OLD = the arm string of the fair run (no focus mode, no exploration, 900-token rulebook) and
# R2BS = the current arm (run3.sh with XPLORE=1). <streams> fresh streams per arm run concurrently, then the frozen
# window-0 test in two shards (sequential passes per shard). Work directory, watchdog and key handling as run3.sh.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE/../../.."
code="$1"; name="$2"; streams="$3"; lcap="$4"; tcap="$5"
case "$name" in p3x_slb_whole_b1*) ;; *) echo "run_b1check.sh: name must start with p3x_slb_whole_b1" >&2; exit 2 ;; esac
[ -n "${ANTHROPIC_API_KEY:-}" ] || { echo "run_b1check.sh: ANTHROPIC_API_KEY is not set" >&2; exit 2; }
( cd "$code" && shasum -a 256 -c SHA256SUMS --quiet ) || { echo "run_b1check.sh: the code snapshot changed" >&2; exit 9; }
KINDS='control.kinds=["constraint","pitfall","map_route","fact","prediction","source_hint","skill"]'
B="R2+l2_block=12+l2_block_max_turns=8+l2_block_max_tool_calls=30+procedures=false+$KINDS"
S="skills_auto=true+skills_thick=true+rules_guard=true"
arms=("R2OLD=$B+$S" "R2BS=$B+l2_block_focus=true+l2_block_tokens=1400+$S+rules_explore=true")
A=(--scenario banking_l1 --windows 0 --arms "${arms[@]}" --provider anthropic --model claude-haiku-5-5
   --learner-thinking --learner-max-tokens 16000 --reps "$streams" --run-id "$name")
vmhome="${SWM_VM_HOME:-/home/$(id -un).guest}"
export SWM_VM_VENV="${SWM_VM_VENV:-$vmhome/swm/slb-venv}"
ledger="${SWM_COST_LEDGER:-/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl}"
work="$(cd .. && pwd)/_runs/$name"; mkdir -p "$work"
run() { SWM_VM_FORWARD="" scripts/vm/run.sh -e SWM_VM_VENV -e ANTHROPIC_API_KEY -- env SWM_COST_LEDGER="$ledger" \
    PYTHONPATH="$code/src" python "$code/experiments/swm3/slb/run.py" "$@" --out "results/swm3/slb/$name" \
    --work "$work" < /dev/null; }
L="/tmp/${name}"; mkdir -p "$L"; rm -f "$L/all_done"
watchdog() { while sleep 30; do
    scripts/vm/run.sh -- bash -c 'a=$(awk "/MemAvailable/ {print int(\$2/1024)}" /proc/meminfo); if [ "$a" -lt 500 ]; then p=$(pgrep -n -f "run.py learn .*--run-id '"$name"'"); [ -n "$p" ] && kill "$p" && echo "watchdog: ${a} MB available, stopped $p"; fi' < /dev/null >> "$L/watchdog.out" 2>&1
  done; }
run plan "${A[@]}" > "$L/plan.out" 2>&1 || { echo "plan failed"; tail -5 "$L/plan.out"; exit 1; }
watchdog & wd=$!; trap 'kill $wd 2>/dev/null' EXIT
learn() {   # <arm> <rep>
    local rc=1
    for attempt in 1 2 3 4 5 6; do
        run learn --arm "$1" --rep "$2" "${A[@]}" --cap "$lcap" > "$L/learn_$1_r$2_$attempt.out" 2>&1; rc=$?
        [ $rc -eq 0 ] && break
        [ $rc -eq 3 ] && { echo "learn $1 r$2: cap reached"; return 3; }
        grep -q "reached its anthropic cap" "$L/learn_$1_r$2_$attempt.out" && { echo "learn $1 r$2: cap reached (in an episode)"; return 3; }
        echo "learn $1 r$2 exit $rc: resuming (attempt $attempt)"; sleep 15
    done
    return $rc
}
pids=(); for x in R2OLD R2BS; do for ((r = 1; r <= streams; r++)); do learn "$x" "$r" & pids+=($!); done; done
bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
[ $bad -eq 0 ] || echo "$name: a learning stream did not complete (tests run on the snapshots that exist)"
tshard() { local rc=1; for pass in 1 2 3; do
    run test "${A[@]}" --cap "$tcap" --shard "$1" --nshards 2 > "$L/test_s$1_$pass.out" 2>&1; rc=$?; [ $rc -eq 3 ] && return 3; done; return $rc; }
tp=(); for s in 0 1; do tshard "$s" & tp+=($!); done
rc=0; for p in "${tp[@]}"; do wait "$p" || rc=1; done
run analyze "${A[@]}" > "$L/analyze.out" 2>&1
echo "run $name done (test rc=$rc)" | tee "$L/all_done"
