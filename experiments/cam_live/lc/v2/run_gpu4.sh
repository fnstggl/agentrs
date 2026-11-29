#!/bin/bash
# after run_gpu.sh: v2 transfer to other mechanics (p4) and v2 transfer on worlds 4-7, same GPU limits
until grep -q "gpu done" /workspace/camlive/runs/cam_live/lc/v2/chain.log 2>/dev/null; do sleep 20; done
sleep 60
/workspace/camlive/.venv_ornith/bin/python /workspace/camlive/runs/cam_live/lc/code_5b3470cf/cam_live/scripts/lc_gpu_batch.py /workspace/camlive/runs/cam_live/lc/code_5b3470cf/cam_live /workspace/camlive/runs/cam_live/lc/v2/gpu_4.txt --slots 3 --hold-s 720 --yield-s 60 --min-free-gb 10 >> /workspace/camlive/runs/cam_live/lc/v2/driver.log 2>&1
echo "$(date -u +%H:%M:%S) gpu4 done" >> /workspace/camlive/runs/cam_live/lc/v2/chain.log
