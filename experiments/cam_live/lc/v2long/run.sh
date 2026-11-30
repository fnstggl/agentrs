#!/bin/bash
# LC v2-long (directive 2026-11-29e: extend while progress continues): v2 with 16 objectives per lifetime (4 passes),
# L on the GPU (3 arm processes, holds <= 720 s + 90 s grace, 60 s gap), NL / R twins on the CPU; matched budgets
L=/workspace/camlive/runs/cam_live/lc
C=/workspace/camlive/runs/cam_live/lc/code_56ace9dd/cam_live
$C/scripts/lc_batch.sh $C $L/v2long/cpu.txt 4 2 >> $L/v2long/batch_cpu.log 2>&1 &
/workspace/camlive/.venv_ornith/bin/python $C/scripts/lc_gpu_batch.py $C $L/v2long/gpu.txt --slots 3 --hold-s 720 --yield-s 60 --min-free-gb 10 >> $L/v2long/driver.log 2>&1
wait
echo "$(date -u +%H:%M:%S) v2long done" >> $L/v2long/driver.log
