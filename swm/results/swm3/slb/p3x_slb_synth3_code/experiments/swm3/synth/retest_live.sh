#!/bin/bash
# experiments/swm3/synth/retest_live.sh <scenario> <source run name> <new run name> <streams> <shards> <cap per shard>
# TEST-ONLY: the frozen window snapshots of <source run name> (arm R3P, no skills) tested again as arm R3Pb =
# the same system with synth_support_min=0 (a unanimous ensemble decides at test also when the decision's signature
# has no full score in the suite). Same learned state, same test tasks; rows go to results/swm3/slb/<new run name>.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE/../../.."
scenario="$1"; src="$2"; name="$3"; streams="$4"; shards="$5"; cap="$6"
case "$scenario" in banking_l2|retail_l1|banking_l1) ;; *) echo "scenario not permitted" >&2; exit 2 ;; esac
case "$name" in p3x_slb_synth_*) ;; *) echo "name must start with p3x_slb_synth_" >&2; exit 2 ;; esac
[ -n "${ANTHROPIC_API_KEY:-}" ] || { echo "ANTHROPIC_API_KEY is not set" >&2; exit 2; }
B='R2+l2=false+l3_every=0+procedures=false+experience_pipeline=false+control.kinds=["skill"]+skills_auto=true+skills_thick=true+synth=true'
# ARM (default R3Pb) / EXTRA (default "+synth_support_min=0"): the arm name and the overrides of the re-test, e.g.
#   ARM=R3Pc EXTRA="+synth_support_min=0+synth_close=true"   (the system makes / checks the closing call)
arm="${ARM:-R3Pb}"; extra="${EXTRA-+synth_support_min=0}"
A=(--scenario "$scenario" --windows "${WINDOWS:-0}" --arms "$arm=$B$extra+snapshot=${SNAP:-R3P}" --provider anthropic
   --model claude-haiku-5-5 --reps "$streams" --run-id "$name" --no-skills)
vmhome="${SWM_VM_HOME:-/home/$(id -un).guest}"
export SWM_VM_VENV="${SWM_VM_VENV:-$vmhome/swm/slb-venv}"
ledger="${SWM_COST_LEDGER:-/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl}"
work="$(cd .. && pwd)/_runs/$src"; [ -d "$work/snaps" ] || { echo "no snapshots in $work" >&2; exit 2; }
run() { SWM_VM_FORWARD="" scripts/vm/run.sh -e SWM_VM_VENV -e ANTHROPIC_API_KEY -- env SWM_COST_LEDGER="$ledger" \
    python experiments/swm3/slb/run.py "$@" --out "results/swm3/slb/$name" --work "$work" < /dev/null; }
L="/tmp/${name}"; mkdir -p "$L" "results/swm3/slb/$name"
run plan "${A[@]}" > "$L/plan.out" 2>&1 || { echo "plan failed"; tail -5 "$L/plan.out"; exit 1; }
for pass in 1 2 3; do
    pids=(); for ((s = 0; s < shards; s++)); do
        run test "${A[@]}" --cap "$cap" --shard "$s" --nshards "$shards" > "$L/test_${pass}_s$s.out" 2>&1 & pids+=($!); done
    bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
    [ $bad -eq 0 ] && break
done
echo "retest $name done (rc=$bad)" | tee "$L/DONE"
