#!/bin/bash
# experiments/swm3/slbfix/retest.sh <code dir> <scenario> <source run name> <new run name> <streams> <shards> <cap per shard>
# TEST-ONLY re-run of the frozen window snapshots of <source run name> (its work directory under ../_runs) with
# another code snapshot: same learned state, same test tasks, only the serving-side code differs. Rows go to
# results/swm3/slb/<new run name>; the learner's exported state is copied from the source run for the report.
# claude-haiku-5-5 as in run3.sh; the key travels as there.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE/../../.."
code="$1"; scenario="$2"; src="$3"; name="$4"; streams="$5"; shards="$6"; cap="$7"
case "$scenario" in banking_l2|retail_l1|banking_l1) ;; *) echo "retest.sh: scenario not permitted" >&2; exit 2 ;; esac
case "$name" in p3x_slb_fix5_*) ;; *) echo "retest.sh: name must start with p3x_slb_fix5_" >&2; exit 2 ;; esac
[ -n "${ANTHROPIC_API_KEY:-}" ] || { echo "retest.sh: ANTHROPIC_API_KEY is not set" >&2; exit 2; }
( cd "$code" && shasum -a 256 -c SHA256SUMS --quiet ) || { echo "retest.sh: the code snapshot changed" >&2; exit 9; }
KINDS='control.kinds=["constraint","pitfall","map_route","fact","prediction","source_hint","skill"]'
B="R2+l2_block=12+l2_block_max_turns=8+l2_block_max_tool_calls=30+procedures=false+$KINDS+l2_block_focus=true+l2_block_tokens=1400"
A=(--scenario "$scenario" --windows "${WINDOWS:-0}" --arms "R2BS=$B+skills_auto=true+skills_thick=true+rules_guard=true"
   --provider anthropic --model claude-haiku-5-5 --learner-thinking --learner-max-tokens 16000 --reps "$streams" --run-id "$name")
vmhome="${SWM_VM_HOME:-/home/$(id -un).guest}"
export SWM_VM_VENV="${SWM_VM_VENV:-$vmhome/swm/slb-venv}"
ledger="${SWM_COST_LEDGER:-/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl}"
work="$(cd .. && pwd)/_runs/$src"; [ -d "$work/snaps" ] || { echo "retest.sh: no snapshots in $work" >&2; exit 2; }
run() { SWM_VM_FORWARD="" scripts/vm/run.sh -e SWM_VM_VENV -e ANTHROPIC_API_KEY -- env SWM_COST_LEDGER="$ledger" \
    PYTHONPATH="$code/src" python "$code/experiments/swm3/slb/run.py" "$@" --out "results/swm3/slb/$name" \
    --work "$work" < /dev/null; }
L="/tmp/${name}"; mkdir -p "$L" "results/swm3/slb/$name"
run plan "${A[@]}" > "$L/plan.out" 2>&1 || { echo "plan failed"; tail -5 "$L/plan.out"; exit 1; }
for f in "results/swm3/slb/$src"/serving_*.jsonl "results/swm3/slb/$src"/blocks_flush_*.jsonl; do [ -f "$f" ] && cp "$f" "results/swm3/slb/$name/"; done
for d in "results/swm3/slb/$src"/rules_*; do [ -d "$d" ] && cp -r "$d" "results/swm3/slb/$name/"; done
for pass in 1 2; do
    pids=(); for ((s = 0; s < shards; s++)); do
        run test "${A[@]}" --cap "$cap" --shard "$s" --nshards "$shards" > "$L/test_${pass}_s$s.out" 2>&1 & pids+=($!); done
    bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
    [ $bad -eq 0 ] && break
done
echo "retest $name done (rc=$bad)"
