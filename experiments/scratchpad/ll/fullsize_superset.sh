#!/bin/bash
# LL full-size superset check: attempt 4 (pre-EU) into a configuration with consequence.enabled (lifetime mode)
export PYTHONPATH=/workspace/camlive/cam_live/src
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock
R=/workspace/camlive/runs/cam_live/ll/fullsize/superset_lifetime
rm -rf $R
cd /workspace/camlive/cam_live
/workspace/camlive/.venv/bin/python -m cam_live.runtime.cli run --config /workspace/camlive/runs/cam_live/ll/cam_live_consequence.yaml --task tasks/lab_staging.yaml --inproc --foreground    --max-iterations 4 --run-dir $R --init-from /workspace/camlive/runs/cam_live/live/discord-100-planning-20261128T223555Z/checkpoints/ckpt_00000093    --init-mode lifetime --no-doctor > $R.log 2>&1
echo "exit $?"
