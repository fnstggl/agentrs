#!/bin/bash
# after run_gpu4.sh: v2 without prioritised replay (does it cost the goal value's ranking?), same GPU limits
until grep -q "gpu4 done" /workspace/camlive/runs/cam_live/lc/v2/chain.log 2>/dev/null; do sleep 20; done
sleep 60
/workspace/camlive/.venv_ornith/bin/python /workspace/camlive/runs/cam_live/lc/code_5b3470cf/cam_live/scripts/lc_gpu_batch.py /workspace/camlive/runs/cam_live/lc/code_5b3470cf/cam_live /workspace/camlive/runs/cam_live/lc/v2/gpu_5.txt --slots 3 --hold-s 720 --yield-s 60 --min-free-gb 10 >> /workspace/camlive/runs/cam_live/lc/v2/driver.log 2>&1
echo "$(date -u +%H:%M:%S) gpu5 done" >> /workspace/camlive/runs/cam_live/lc/v2/chain.log
