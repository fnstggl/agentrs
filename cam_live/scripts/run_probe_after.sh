#!/bin/bash
# Wait until the GPU's evaluation chain has finished, then run the generation probe with the trained (E) and the
# pre-learning (F) weights on that GPU. The chain's pattern is assembled at run time so this script never matches it.
GPU=$1; CHAIN_ARGS=$2; EW=$3; FW=$4; OUT=$5
PAT="sl_chain"".sh $CHAIN_ARGS"
while pgrep -f -- "$PAT" >/dev/null; do sleep 30; done
REPO=/workspace/agentrs
export CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 HF_HOME=/workspace/agentrs-cache/hf_home CAM_LIVE_HOME=$REPO/runs/cam_live \
       PYTHONHASHSEED=0 PYTHONPATH=$REPO/cam_live/src
mkdir -p "$OUT"
for W in E F; do
  [ $W = E ] && WP=$EW || WP=$FW
  $REPO/.venv_ornith/bin/python $REPO/cam_live/scripts/lcl_generation_probe.py --weights "$WP" --name $W \
      --out "$OUT/probe_$W.json" --seeds 0,1,2 >> "$OUT/probe_$W.log" 2>&1
done
echo "$(date -u +%FT%TZ) GPU $GPU: probe done" >> $REPO/runs/cam_live/sl/main/chain.log
