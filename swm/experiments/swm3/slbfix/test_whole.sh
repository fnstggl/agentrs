#!/bin/bash
# experiments/swm3/slbfix/test_whole.sh <code dir> <scenario> <name> <streams> <test cap per shard>
# TEST-ONLY completion of a stopped p3x_slb_whole_* run: the frozen test of every window snapshot that already
# exists (no learning is started). Same arm string and arguments as run_whole.sh (the pinned plan must match), two
# shards, two sequential passes per shard (the second re-runs units that ended in an error row). Exit 4 of a pass
# means windows without a snapshot remain untested -- expected here.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE/../../.."
code="$1"; scenario="$2"; name="$3"; streams="$4"; tcap="$5"
case "$scenario" in banking_l2|retail_l1) ;; *) echo "test_whole.sh: scenario not permitted" >&2; exit 2 ;; esac
case "$name" in p3x_slb_whole_*) ;; *) echo "test_whole.sh: name must start with p3x_slb_whole_" >&2; exit 2 ;; esac
[ -n "${ANTHROPIC_API_KEY:-}" ] || { echo "test_whole.sh: ANTHROPIC_API_KEY is not set" >&2; exit 2; }
( cd "$code" && shasum -a 256 -c SHA256SUMS --quiet ) || { echo "test_whole.sh: the code snapshot changed" >&2; exit 9; }
KINDS='control.kinds=["constraint","pitfall","map_route","fact","prediction","source_hint","skill"]'
B="R2+l2_block=12+l2_block_max_turns=8+l2_block_max_tool_calls=30+procedures=false+$KINDS+l2_block_focus=true+l2_block_tokens=1400"
A=(--scenario "$scenario" --arms "R2BS=$B+skills_auto=true+skills_thick=true+rules_guard=true+rules_explore=true"
   --provider anthropic --model claude-haiku-5-5 --learner-thinking --learner-max-tokens 16000 --reps "$streams" --run-id "$name")
vmhome="${SWM_VM_HOME:-/home/$(id -un).guest}"
export SWM_VM_VENV="${SWM_VM_VENV:-$vmhome/swm/slb-venv}"
ledger="${SWM_COST_LEDGER:-/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl}"
work="$(cd .. && pwd)/_runs/$name"
run() { SWM_VM_FORWARD="" scripts/vm/run.sh -e SWM_VM_VENV -e ANTHROPIC_API_KEY -- env SWM_COST_LEDGER="$ledger" \
    PYTHONPATH="$code/src" python "$code/experiments/swm3/slb/run.py" "$@" --out "results/swm3/slb/$name" \
    --work "$work" < /dev/null; }
L="/tmp/${name}"; mkdir -p "$L"; rm -f "$L/tests_done"
tshard() { local rc=1; for pass in 1 2; do
    run test "${A[@]}" --cap "$tcap" --shard "$1" --nshards 2 > "$L/testonly_s$1_$pass.out" 2>&1; rc=$?; [ $rc -eq 3 ] && return 3; done; return $rc; }
tp=(); for s in 0 1; do tshard "$s" & tp+=($!); done
rcs=""; for p in "${tp[@]}"; do wait "$p"; rcs="$rcs $?"; done
echo "tests of $name on existing snapshots done (shard exit codes:$rcs)" | tee "$L/tests_done"
