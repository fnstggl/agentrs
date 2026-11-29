#!/bin/bash
# LC main chain (docs/LC.md 3): phase 1 (L, NL, R) then phase 3 (transfer / swap from phase 1's L weights) on 8
# slots; in parallel the ablations (phase 2) on 4 slots. All from the frozen code copy CODE_DIR.
#   lc_chain.sh CODE_DIR ROOT
C=$1; R=$2; J=$C/scripts/lc_jobs.sh; B=$C/scripts/lc_batch.sh
mkdir -p $R
W="0 1 2 3 4 5 6 7"
( $J p1 $R "$W" | sort -t' ' -k2,2r > $R/jobs_p1.txt          # NL / R first (fast), then L
  $B $C $R/jobs_p1.txt 8 4 >> $R/batch_p1.log 2>&1
  $J p3 $R "$W" > $R/jobs_p3.txt
  $B $C $R/jobs_p3.txt 8 4 >> $R/batch_p3.log 2>&1
  $J p4 $R "0 1 2 3" > $R/jobs_p4.txt
  $B $C $R/jobs_p4.txt 8 4 >> $R/batch_p4.log 2>&1
  echo "$(date -u +%H:%M:%S) main done" >> $R/chain.log ) &
( $J p2 $R "$W" | grep -E -- "--arm (L1|Lh) " > $R/jobs_p2a.txt
  $B $C $R/jobs_p2a.txt 4 4 >> $R/batch_p2.log 2>&1
  $J p2 $R "0 1 2 3" | grep -E -- "--arm (LnoA|LnoH|LnoT) " > $R/jobs_p2b.txt
  $B $C $R/jobs_p2b.txt 4 4 >> $R/batch_p2.log 2>&1
  echo "$(date -u +%H:%M:%S) ablations done" >> $R/chain.log ) &
wait
