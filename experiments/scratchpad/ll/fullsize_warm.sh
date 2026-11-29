#!/bin/bash
# LL full-size warm-start check: attempt 4's checkpoint -> new runs in both modes (LabWorld task, in-process, real model)
set -u
export PYTHONPATH=/workspace/camlive/cam_live/src
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock
PY=/workspace/camlive/.venv/bin/python
SRC=/workspace/camlive/runs/cam_live/live/discord-100-planning-20261128T223555Z/checkpoints/ckpt_00000093
OUT=/workspace/camlive/runs/cam_live/ll/fullsize
mkdir -p $OUT
cd /workspace/camlive/cam_live
for MODE in ${MODES:-weights lifetime}; do
  R=$OUT/$MODE
  rm -rf $R
  echo "=== $MODE $(date -u +%H:%M:%S)"
  $PY -m cam_live.runtime.cli run --task tasks/lab_staging.yaml --inproc --foreground --max-iterations ${ITER:-6} \
      --run-dir $R --init-from $SRC --init-mode $MODE --no-doctor > $OUT/$MODE.log 2>&1
  echo "exit $? $(date -u +%H:%M:%S)"
done
