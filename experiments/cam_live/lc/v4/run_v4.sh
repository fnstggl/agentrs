#!/bin/bash
# LC v4: NL twin on the CPU now; L on the GPU after the current GPU queue is done (same limits: 3 arm processes,
# holds <= 720 s + 90 s grace, 60 s gap)
L=/workspace/camlive/runs/cam_live/lc
C4=$L/code_c48ed279/cam_live
$C4/scripts/lc_batch.sh $C4 $L/v4/cpu_v4.txt 4 2 >> $L/v4/batch_cpu.log 2>&1 &
until grep -q "gpu queue done" $L/gpu_queue.log 2>/dev/null; do sleep 20; done
sleep 60
/workspace/camlive/.venv_ornith/bin/python $C4/scripts/lc_gpu_batch.py $C4 $L/v4/gpu_v4.txt --slots 3 --hold-s 720 \
    --yield-s 60 --min-free-gb 10 >> $L/v4/driver.log 2>&1
wait
echo "$(date -u +%H:%M:%S) v4 done" >> $L/v4/driver.log
