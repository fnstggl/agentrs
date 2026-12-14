#!/bin/bash
# experiments/swm3/synth/run_synth2.sh: the registered all-window measurement (prereg section "p3x_slb_synth2" of
# results/swm3/slb/p3x_slb_synth_PREREG.md): hardened R3P, three fresh streams per scenario through ALL windows,
# then every window's test set on a private copy of that window's snapshot. banking_l2 first, then retail_l1.
# Re-invoking it resumes: finished streams and written test rows are kept (run_live.sh / run.py checkpoints).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SYNTH_EXTRA="+synth_close=true+synth_support_min=0+synth_folds=3+synth_first=1+synth_serve_min=10+synth_budget_case=0.003"
export TEST_SHARDS=4
WINDOWS=0,1,2,3,4 "$HERE/run_live.sh" banking_l2 p3x_slb_synth2_banking_l2 3 3.00 0.75
WINDOWS=0,1,2,3,4,5 "$HERE/run_live.sh" retail_l1 p3x_slb_synth2_retail_l1 3 3.70 0.55
echo "p3x_slb_synth2 done" | tee /tmp/p3x_slb_synth2.DONE
