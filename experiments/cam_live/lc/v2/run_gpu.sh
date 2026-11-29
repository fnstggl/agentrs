#!/bin/bash
# LC v2 on the GPU: at most 3 arm processes, holds <= 720 s + 90 s stop grace (<= 840 s), 60 s gap between holds
D="/workspace/camlive/.venv_ornith/bin/python /workspace/camlive/runs/cam_live/lc/code_5b3470cf/cam_live/scripts/lc_gpu_batch.py /workspace/camlive/runs/cam_live/lc/code_5b3470cf/cam_live"
for f in gpu_1 gpu_2 gpu_3; do $D /workspace/camlive/runs/cam_live/lc/v2/$f.txt --slots 3 --hold-s 720 --yield-s 60 --min-free-gb 10 >> /workspace/camlive/runs/cam_live/lc/v2/driver.log 2>&1; done
echo "$(date -u +%H:%M:%S) gpu done" >> /workspace/camlive/runs/cam_live/lc/v2/chain.log
