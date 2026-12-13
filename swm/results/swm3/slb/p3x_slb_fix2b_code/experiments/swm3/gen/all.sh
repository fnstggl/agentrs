#!/bin/bash
# experiments/swm3/gen/all.sh <code dir> banking_l2 | retail_l1 <test shards>
# The pre-registered sequence of results/swm3/slb/p3x_slb_gen_PREREG.md, one stage per call: banking_l2 first
# (fixed caps, 6 test shards), then retail_l1 with what remains of the task cap (retail_caps.py; the number of test
# shards is a VM-disk decision and changes nothing else), each followed by the frozen analysis (the snapshot's
# experiments/swm3/full/analyze.py). Exit 1 on a failure that is not a cap: the stage is then resumed by the same
# call (run.py resumes streams and shards; finished parts cost nothing; written retail caps are read back).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE/../../.."
code="$1"; stage="$2"; R="results/swm3/slb"
LEDGER="${SWM_COST_LEDGER:-/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl}"
report() { python3 "$code/experiments/swm3/full/analyze.py" "s1=$R/$1" --out "$R/$1/gen_report.json" > "$R/$1/gen_report.txt" 2>&1 || echo "analyze $1 failed"; }
case "$stage" in
banking_l2)
    n=p3x_slb_gen_banking_l2_m1
    "$HERE/run.sh" "$code" banking_l2 "$n" 6 "R1 R2B R2BS" "R0 R1 R2B R2BS" "R1:0.70,R2B:1.00,R2BS:0.86" 0.19; rc=$? ;;
retail_l1)
    n=p3x_slb_gen_retail_l1_m1; shards="$3"; caps="$R/p3x_slb_gen_retail_l1_caps.json"
    [ -s "$caps" ] || python3 "$HERE/retail_caps.py" "$LEDGER" "$shards" > "$caps" || { echo "all.sh: retail caps failed"; exit 1; }
    get() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$caps" "$1"; }
    [ "$(get shards)" = "$shards" ] || { echo "all.sh: $caps was written for $(get shards) shards"; exit 2; }
    echo "all.sh: retail caps $(get learn_caps) test $(get test_cap_per_shard) x $shards arms $(get test_arms)"
    "$HERE/run.sh" "$code" retail_l1 "$n" "$shards" "R1 R2B R2BS" "$(get test_arms)" "$(get learn_caps)" "$(get test_cap_per_shard)"; rc=$? ;;
*) echo "all.sh: stage must be banking_l2 or retail_l1" >&2; exit 2 ;;
esac
echo "all.sh: $n exit $rc"
[ $rc -eq 0 ] || [ $rc -eq 3 ] || exit 1
report "$n"
echo "all.sh: $stage done"
