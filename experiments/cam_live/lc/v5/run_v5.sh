#!/bin/bash
# LC v5: v3 (hindsight-evidence gate) with the one-step value (arm L1) - coordinator 23:15; after v4, same GPU limits
L=/workspace/camlive/runs/cam_live/lc
C4=/workspace/camlive/runs/cam_live/lc/code_c48ed279/cam_live
until grep -q "v4 done" $L/v4/driver.log 2>/dev/null; do sleep 20; done
sleep 60
/workspace/camlive/.venv_ornith/bin/python $C4/scripts/lc_gpu_batch.py $C4 $L/v5/gpu_v5.txt --slots 3 --hold-s 720 --yield-s 60 --min-free-gb 10 >> $L/v5/driver.log 2>&1
echo "$(date -u +%H:%M:%S) v5 done" >> $L/v5/driver.log
