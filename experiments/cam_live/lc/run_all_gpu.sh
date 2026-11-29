#!/bin/bash
# LC GPU queue after 22:05 (priority order), one driver: at most 3 arm processes inside each hold, holds <= 720 s
# + 90 s stop grace (<= 840 s), 60 s gap between holds. Resumable: re-running skips finished runs.
L=/workspace/camlive/runs/cam_live/lc
C3=$L/code_5e447e5d/cam_live
cat $L/v2/gpu_2.txt $L/v3/gpu_v3.txt $L/v2/gpu_4.txt $L/v2/gpu_3.txt $L/v2/gpu_5.txt > $L/gpu_queue.txt
/workspace/camlive/.venv_ornith/bin/python $C3/scripts/lc_gpu_batch.py $C3 $L/gpu_queue.txt --slots 3 --hold-s 720 \
    --yield-s 60 --min-free-gb 10 >> $L/gpu_queue.log 2>&1
echo "$(date -u +%H:%M:%S) gpu queue done" >> $L/gpu_queue.log
