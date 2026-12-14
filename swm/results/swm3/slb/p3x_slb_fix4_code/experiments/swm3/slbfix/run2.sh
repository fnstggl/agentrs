#!/bin/bash
# experiments/swm3/slbfix/run2.sh <code dir> <scenario> <name> <streams: 1|2> <learn cap per stream> <test cap> [extra run.py args...]
# Round 2 fast test with claude-haiku-5-5 as executor and learner (run.py --provider anthropic): WINDOW 0 of one
# permitted scenario, arms R2BS and R1B (both in focus mode), <streams> fresh learning streams per arm, then the
# frozen window-0 test of every stream. The key is taken from the environment (ANTHROPIC_API_KEY) and forwarded on
# ssh's stdin by scripts/vm/run.sh; never echoed, never on a command line. No DeepSeek key is forwarded.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE/../../.."
code="$1"; scenario="$2"; name="$3"; streams="$4"; lcap="$5"; tcap="$6"; shift 6
case "$scenario" in banking_l2|retail_l1|banking_l1) ;; *) echo "run2.sh: scenario not permitted" >&2; exit 2 ;; esac
case "$name" in p3x_slb_fix3_*|p3x_slb_fix4_*) ;; *) echo "run2.sh: name must start with p3x_slb_fix3_ or p3x_slb_fix4_" >&2; exit 2 ;; esac
[ -n "${ANTHROPIC_API_KEY:-}" ] || { echo "run2.sh: ANTHROPIC_API_KEY is not set" >&2; exit 2; }
( cd "$code" && shasum -a 256 -c SHA256SUMS --quiet ) || { echo "run2.sh: the code snapshot changed" >&2; exit 9; }
KINDS='control.kinds=["constraint","pitfall","map_route","fact","prediction","source_hint","skill"]'
B="R2+l2_block=12+l2_block_max_turns=8+l2_block_max_tool_calls=30+procedures=false+$KINDS+l2_block_focus=true+l2_block_tokens=1400"
arms=("R2BS=$B+skills_auto=true+skills_thick=true+rules_guard=true" "R1B=$B+l2_block_mode=notes+skills=none")
larms="R2BS R1B"
if [ "${ONLY_R2BS:-0}" = 1 ]; then arms=("${arms[0]}"); larms="R2BS"; fi   # round 3: R1B is reused from round 2
A=(--scenario "$scenario" --windows "${WINDOWS:-0}" --arms "${arms[@]}" --provider anthropic --model claude-haiku-5-5
   --learner-thinking --learner-max-tokens 16000 --reps "$streams" --run-id "$name" "$@")
vmhome="${SWM_VM_HOME:-/home/$(id -un).guest}"
export SWM_VM_VENV="${SWM_VM_VENV:-$vmhome/swm/slb-venv}"
ledger="${SWM_COST_LEDGER:-/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl}"
run() { SWM_VM_FORWARD="" scripts/vm/run.sh -e SWM_VM_VENV -e ANTHROPIC_API_KEY -- env SWM_COST_LEDGER="$ledger" \
    PYTHONPATH="$code/src" python "$code/experiments/swm3/slb/run.py" "$@" --out "results/swm3/slb/$name" \
    --work "$vmhome/swm/runs/slb/$name" < /dev/null; }
L="/tmp/${name}"; mkdir -p "$L"
run plan "${A[@]}" > "$L/plan.out" 2>&1 || { echo "plan failed"; tail -5 "$L/plan.out"; exit 1; }
learn() {   # <arm> <rep>
    local rc=1
    for attempt in 1 2 3 4; do
        run learn --arm "$1" --rep "$2" "${A[@]}" --cap "$lcap" > "$L/learn_$1_r$2_$attempt.out" 2>&1; rc=$?
        [ $rc -eq 0 ] && break
        [ $rc -eq 3 ] && { echo "learn $1 r$2: cap reached"; return 3; }
        grep -q "reached its anthropic cap" "$L/learn_$1_r$2_$attempt.out" && { echo "learn $1 r$2: cap reached (in an episode)"; return 3; }
        echo "learn $1 r$2 exit $rc: resuming (attempt $attempt)"; sleep 15
    done
    return $rc
}
if [ "${SKIP_LEARN:-0}" != 1 ]; then
    pids=(); for x in $larms; do for ((r = 1; r <= streams; r++)); do learn "$x" "$r" & pids+=($!); done; done
    bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
    [ $bad -eq 0 ] || echo "$name: a learning stream did not complete (tests run on the snapshots that exist)"
fi
rc=1
for attempt in 1 2; do
    run test "${A[@]}" --cap "$tcap" > "$L/test_$attempt.out" 2>&1; rc=$?
    run test "${A[@]}" --cap "$tcap" >> "$L/test_$attempt.out" 2>&1; rc=$?
    [ $rc -eq 0 ] && break
done
run analyze "${A[@]}" > "$L/analyze.out" 2>&1
echo "run $name done (test rc=$rc)"
