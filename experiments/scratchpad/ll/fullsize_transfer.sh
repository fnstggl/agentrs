#!/bin/bash
# LL full-size smoke of the transfer protocol (short: 1 seed, 3 decisions per objective)
export PYTHONPATH=/workspace/camlive/cam_live/src
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock
R=/workspace/camlive/runs/cam_live/ll/full_transfer
rm -rf $R
cd /workspace/camlive/cam_live
/workspace/camlive/.venv/bin/python -m cam_live.eval.transfer protocol --train SW:rle --test MECH:7 --seeds 0 \
   --root $R --decisions 3 --plan-decisions 3 --port-base 19480 > $R.log 2>&1
echo "exit $?"
