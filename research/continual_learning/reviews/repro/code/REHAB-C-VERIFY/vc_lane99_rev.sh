#!/bin/bash
# REHAB-C-VERIFY CPU 99: VC1 primary in descending seed order (meets lane 96 in the middle; DONE cells skipped,
# cells deterministic so a rare double run writes identical results), then VC1 markov descending.
cd "$(dirname "$0")/../../../.."
for ph in primary markov; do
  for s in $(seq 119 -1 100); do
    reviews/repro/code/REHAB-C-VERIFY/vc_lane_phase.sh 99 $ph $s-$s
  done
done
echo LANE99_DONE
