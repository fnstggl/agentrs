#!/bin/bash
# LC v3's no-update arm (cheap: no gradient steps) on the CPU
L=/workspace/camlive/runs/cam_live/lc
C3=$L/code_5e447e5d/cam_live
$C3/scripts/lc_batch.sh $C3 $L/v3/cpu_v3.txt 4 2 >> $L/v3/batch_cpu.log 2>&1
echo "$(date -u +%H:%M:%S) cpu v3 done" >> $L/v3/batch_cpu.log
