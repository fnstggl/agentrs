#!/bin/bash
# experiments/swm3/slbfix/run.sh <code dir> <scenario: banking_l2|retail_l1> <name> <learn cap per arm> <test cap> [fake]
# Fast test of the block-learner fix (results/swm3/slb/p3x_slb_fix2_PREREG.md): WINDOW 0 ONLY of one permitted
# scenario, two arms, one learning stream each, then the frozen window-0 test of both arms.
#   R2BS = checked rulebook in focus mode + thick skills + guard     R1B = fair notes in focus mode (same sessions,
#   material, pre-analysis and exhausted-reply handling; free text; no skills)
# With "fake" as 6th argument: run.py --fake (scripted executor and learners, no key, no API call, no ledger row),
# 14 serving + 4 test tasks: mechanics only. Live calls go through experiments/swm3/full/live.sh (key handling,
# snapshot check).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE/../../.."
code="$1"; scenario="$2"; name="$3"; lcap="$4"; tcap="$5"; fake="${6:-}"
case "$scenario" in banking_l2|retail_l1|banking_l1) ;; *) echo "slbfix/run.sh: scenario not permitted" >&2; exit 2 ;; esac
case "$name" in p3x_slb_fix2_*) ;; *) echo "slbfix/run.sh: name must start with p3x_slb_fix2_" >&2; exit 2 ;; esac
KINDS='control.kinds=["constraint","pitfall","map_route","fact","prediction","source_hint","skill"]'
B="R2+l2_block=12+l2_block_max_turns=8+l2_block_max_tool_calls=30+procedures=false+$KINDS+l2_block_focus=true+l2_block_tokens=1400"
arms=("R2BS=$B+skills_auto=true+skills_thick=true+rules_guard=true" "R1B=$B+l2_block_mode=notes+skills=none")
A=(--scenario "$scenario" --windows 0 --arms "${arms[@]}" --learner-thinking --learner-max-tokens 16000 --run-id "$name")
vmhome="${SWM_VM_HOME:-/home/$(id -un).guest}"
if [ "$fake" = fake ]; then
    export SWM_VM_VENV="${SWM_VM_VENV:-$vmhome/swm/slb-venv}"
    run() { env -u DEEPSEEK_API_KEY SWM_VM_FORWARD="" scripts/vm/run.sh -e SWM_VM_VENV -- env PYTHONPATH="$code/src" \
        python "$code/experiments/swm3/slb/run.py" "$@" --fake --serving-per-window 14 --test-per-window 4 \
        --out "results/swm3/slb/$name" --work "$vmhome/swm/runs/slb/$name" < /dev/null; }
else
    run() { "$HERE/../full/live.sh" "$code" "$name" "$@" < /dev/null; }
fi
L="/tmp/${name}"; mkdir -p "$L"
run plan "${A[@]}" > "$L/plan.out" 2>&1 || { echo "plan failed"; tail -5 "$L/plan.out"; exit 1; }
learn() {
    local rc=1
    for attempt in 1 2 3; do
        run learn --arm "$1" "${A[@]}" --cap "$lcap" > "$L/learn_$1_$attempt.out" 2>&1; rc=$?
        [ $rc -eq 0 ] && break
        [ $rc -eq 3 ] && { echo "learn $1: cap reached"; return 3; }
        # a cap reached inside an episode is reported by run.py as an executor error: do not resume into it
        grep -q "cap \$[0-9.]* reached" "$L/learn_$1_$attempt.out" && { echo "learn $1: cap reached (in an episode)"; return 3; }
        echo "learn $1 exit $rc: resuming (attempt $attempt)"; sleep 15
    done
    return $rc
}
pids=(); for x in R2BS R1B; do learn "$x" & pids+=($!); done
bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
[ $bad -eq 0 ] || echo "$name: a learning stream did not complete (tests run on the snapshots that exist)"
rc=1
for attempt in 1 2; do
    run test "${A[@]}" --cap "$tcap" > "$L/test_$attempt.out" 2>&1; rc=$?
    run test "${A[@]}" --cap "$tcap" >> "$L/test_$attempt.out" 2>&1; rc=$?
    [ $rc -eq 0 ] && break
done
run analyze "${A[@]}" > "$L/analyze.out" 2>&1
echo "run $name done (learn bad=$bad, test rc=$rc)"
