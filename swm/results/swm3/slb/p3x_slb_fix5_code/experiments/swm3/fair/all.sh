#!/bin/bash
# experiments/swm3/fair/all.sh <code dir> s1 | s2 | report
# The pre-registered sequence of results/swm3/slb/p3x_slb_fair_PREREG.md, one stage per call. s1: fixed caps. s2:
# caps from what remains of the task cap (caps.py; written once to p3x_slb_fair_s2_caps.json and read back on a
# resume). report: experiments/swm3/fair/analyze.py of the snapshot over both streams. A stage that failed for a
# reason other than a cap (exit 1) is resumed by the same call: run.py resumes streams and shards.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE/../../.."
code="$1"; stage="$2"; R="results/swm3/slb"
LEDGER="${SWM_COST_LEDGER:-/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl}"
cmp -s "$HERE/caps.py" "$code/experiments/swm3/fair/caps.py" && cmp -s "$HERE/all.sh" "$code/experiments/swm3/fair/all.sh" \
    || { echo "all.sh: launcher differs from the snapshot" >&2; exit 9; }
case "$stage" in
s1) "$HERE/run.sh" "$code" s1 "R1B R2B R1BS R2BS" "R1B:0.52,R2B:0.54,R1BS:0.48,R2BS:0.48" 0.17; rc=$? ;;
s2) caps="$R/p3x_slb_fair_s2_caps.json"
    [ -s "$caps" ] || python3 "$code/experiments/swm3/fair/caps.py" "$LEDGER" > "$caps" || { echo "all.sh: no s2 arm can be funded: $(cat "$caps")"; exit 3; }
    get() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$caps" "$1"; }
    echo "all.sh: s2 arms $(get arms) caps $(get learn_caps) test $(get test_cap_per_shard) x 2"
    "$HERE/run.sh" "$code" s2 "$(get arms)" "$(get learn_caps)" "$(get test_cap_per_shard)"; rc=$? ;;
report)
    args=(); for s in s1 s2; do [ -f "$R/p3x_slb_fair_$s/plan.json" ] && args+=("$s=$R/p3x_slb_fair_$s"); done
    python3 "$code/experiments/swm3/fair/analyze.py" "${args[@]}" --ledger "$LEDGER" --out "$R/p3x_slb_fair_report.json" > "$R/p3x_slb_fair_report.txt" 2>&1; rc=$?
    echo "all.sh: report exit $rc"; exit $rc ;;
*) echo "all.sh: stage must be s1, s2 or report" >&2; exit 2 ;;
esac
echo "all.sh: p3x_slb_fair_$stage exit $rc"
[ $rc -eq 0 ] || [ $rc -eq 3 ] || exit 1
exit $rc
