#!/bin/bash
# One process per seed (a second agent in the same process does not fit next to the first on a 24 GB GPU).
GPU=$1; NAME=$2; W=$3; OUT=$4; shift 4
REPO=/workspace/agentrs
export CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 HF_HOME=/workspace/agentrs-cache/hf_home CAM_LIVE_HOME=$REPO/runs/cam_live \
       PYTHONHASHSEED=0 PYTHONPATH=$REPO/cam_live/src
for S in "$@"; do
  $REPO/.venv_ornith/bin/python $REPO/cam_live/scripts/lcl_generation_probe.py --weights "$W" --name ${NAME}_s$S \
      --out "$OUT/probe_${NAME}_s$S.json" --seeds $S --root "$OUT/probe_${NAME}_s$S" >> "$OUT/probe_${NAME}_s$S.log" 2>&1
done
echo "$(date -u +%FT%TZ) probe $NAME seeds $* done" >> $REPO/runs/cam_live/sl/main/chain.log
