#!/bin/bash
# LC v6: L on the GPU (3 arm processes, holds <= 720 s + 90 s grace, 60 s gap), its no-update twin on the CPU
L=/workspace/camlive/runs/cam_live/lc
C6=/workspace/camlive/runs/cam_live/lc/code_f027c09b/cam_live
$C6/scripts/lc_batch.sh $C6 $L/v6/cpu_v6.txt 4 2 >> $L/v6/batch_cpu.log 2>&1 &
/workspace/camlive/.venv_ornith/bin/python $C6/scripts/lc_gpu_batch.py $C6 $L/v6/gpu_v6.txt --slots 3 --hold-s 720 --yield-s 60 --min-free-gb 10 >> $L/v6/driver.log 2>&1
wait
echo "$(date -u +%H:%M:%S) v6 done" >> $L/v6/driver.log
