#!/bin/bash
# LC main chain, resumable (2026-11-29 20:55 restart): every phase's job list is regenerated; lc_batch.sh skips any
# run directory that already has its summary.json, so re-running this script resumes where it stopped.
C=/workspace/camlive/runs/cam_live/lc/code_888d7a97/cam_live
R=/workspace/camlive/runs/cam_live/lc/main
J=$C/scripts/lc_jobs.sh; B=$C/scripts/lc_batch.sh
W="0 1 2 3 4 5 6 7"
P=${LC_SLOTS:-8}; T=${LC_T:-5}
echo "$(date -u +%H:%M:%S) resume start" >> $R/chain.log
$J p1 $R "$W" | sort -t' ' -k2,2r > $R/jobs_p1.txt;  $B $C $R/jobs_p1.txt $P $T >> $R/batch_p1.log 2>&1
$J p3 $R "$W" > $R/jobs_p3.txt;                       $B $C $R/jobs_p3.txt $P $T >> $R/batch_p3.log 2>&1
$J p2 $R "$W" | grep -E -- "--arm (L1|Lh) " > $R/jobs_p2a.txt; $B $C $R/jobs_p2a.txt $P $T >> $R/batch_p2.log 2>&1
$J p4 $R "0 1 2 3" > $R/jobs_p4.txt;                   $B $C $R/jobs_p4.txt $P $T >> $R/batch_p4.log 2>&1
$J p2 $R "0 1 2 3" | grep -E -- "--arm (LnoA|LnoH|LnoT) " > $R/jobs_p2b.txt; $B $C $R/jobs_p2b.txt $P $T >> $R/batch_p2.log 2>&1
$J p3h $R "0 1 2 3" > $R/jobs_p3h.txt;                 $B $C $R/jobs_p3h.txt $P $T >> $R/batch_p3h.log 2>&1
echo "$(date -u +%H:%M:%S) resume done" >> $R/chain.log
