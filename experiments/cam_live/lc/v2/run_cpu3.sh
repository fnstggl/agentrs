#!/bin/bash
# v2 ablations L1 / Lh on worlds 4-7 on the CPU (worlds 0-3 run on the GPU queue)
/workspace/camlive/runs/cam_live/lc/code_5b3470cf/cam_live/scripts/lc_batch.sh /workspace/camlive/runs/cam_live/lc/code_5b3470cf/cam_live /workspace/camlive/runs/cam_live/lc/v2/cpu_3.txt 8 3 >> /workspace/camlive/runs/cam_live/lc/v2/batch_cpu.log 2>&1
echo "$(date -u +%H:%M:%S) cpu_3 done" >> /workspace/camlive/runs/cam_live/lc/v2/batch_cpu.log
