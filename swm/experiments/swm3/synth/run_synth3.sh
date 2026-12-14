#!/bin/bash
# experiments/swm3/synth/run_synth3.sh: the RE-MEASUREMENT after the fixes of RESULTS.md L9 (resume, proposer cost,
# change vote, stale ensemble). Registered in p3x_slb_synth_PREREG.md, section p3x_slb_synth3.
#   retail_l1: three fresh streams through all six windows, then every window's test set on that window's snapshot;
#   banking_l2: ONE more fresh stream through all five windows (the third stream the first run lost), then its tests.
# The arm is the registered arm of p3x_slb_synth2 plus two options:
#   synth_show_chars=150000    a proposer prompt lists at most 150,000 characters of cases (failing cases + a
#                              stratified sample of the passing ones); every program is checked on the whole suite
#   synth_budget_window=0.50   hard proposer budget per window and stream, USD
# Re-invoking it resumes: finished streams and written test rows are kept; a resumed stream does not flush a
# finished window again.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SYNTH_EXTRA="+synth_close=true+synth_support_min=0+synth_folds=3+synth_first=1+synth_serve_min=10+synth_budget_case=0.003+synth_show_chars=150000+synth_budget_window=0.50"
export TEST_SHARDS=4
# frozen code: results/swm3/slb/p3x_slb_synth3_code (experiments/swm3/full/snapshot.sh); run.py and src come from it
export SWM_CODE="${SWM_CODE:-$HERE/../../../results/swm3/slb/p3x_slb_synth3_code}"
[ -f "$SWM_CODE/SHA256SUMS" ] || { echo "run_synth3.sh: take the snapshot first (experiments/swm3/full/snapshot.sh $SWM_CODE)" >&2; exit 2; }
WINDOWS=0,1,2,3,4,5 "$HERE/run_live.sh" retail_l1 p3x_slb_synth3_retail_l1 3 4.20 0.55
WINDOWS=0,1,2,3,4 "$HERE/run_live.sh" banking_l2 p3x_slb_synth3_banking_l2 1 3.00 0.75
echo "p3x_slb_synth3 done" | tee /tmp/p3x_slb_synth3.DONE
