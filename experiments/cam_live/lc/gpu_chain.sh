#!/bin/bash
# LC main chain on the GPU (holds <= 720 s of the shared lock), resumable: re-running skips finished runs.
C=${LC_CODE:-/workspace/camlive/runs/cam_live/lc/code_5e0b58ce/cam_live}
R=/workspace/camlive/runs/cam_live/lc/main_gpu
J=$C/scripts/lc_jobs.sh; D="/workspace/camlive/.venv_ornith/bin/python $C/scripts/lc_gpu_batch.py $C"
W="0 1 2 3 4 5 6 7"
mkdir -p $R; echo "$(date -u +%H:%M:%S) chain start (code $C)" >> $R/chain.log
$J p1 $R "$W" | sort -t' ' -k2,2r > $R/jobs_p1.txt
$D $R/jobs_p1.txt --slots 8 >> $R/driver.log 2>&1
$J p3 $R "$W" > $R/jobs_p3.txt
$J p2 $R "$W" | grep -E -- "--arm (L1|Lh) " > $R/jobs_p2a.txt
$D $R/jobs_p3.txt $R/jobs_p2a.txt --slots 8 >> $R/driver.log 2>&1
$J p4 $R "0 1 2 3" > $R/jobs_p4.txt
$J p2 $R "0 1 2 3" | grep -E -- "--arm (LnoA|LnoH|LnoT) " > $R/jobs_p2b.txt
$J p3h $R "0 1 2 3" > $R/jobs_p3h.txt
$D $R/jobs_p4.txt $R/jobs_p2b.txt $R/jobs_p3h.txt --slots 8 >> $R/driver.log 2>&1
echo "$(date -u +%H:%M:%S) chain done" >> $R/chain.log
