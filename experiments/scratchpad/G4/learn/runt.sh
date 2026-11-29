#!/bin/bash
# usage: runt.sh <name> <pytest args...>
G=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/G4/learn
name=$1; shift
cd $G
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock HF_HUB_OFFLINE=1 HF_HOME=/workspace/.hf_home PYTHONPATH=$G/cam_live/src OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
date -u +%FT%TZ > logs/$name.start
/workspace/camlive/.venv/bin/python -m pytest "$@" -q --rootdir=cam_live -p no:cacheprovider --junitxml=$G/junit/$name.xml > logs/$name.log 2>&1
echo "exit $?" >> logs/$name.log
date -u +%FT%TZ >> logs/$name.log
