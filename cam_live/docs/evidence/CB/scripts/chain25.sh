#!/bin/bash
# BB / Workstream A: the full-size Ornith-in-CAM check (coordinated window, >= 25 GB free) before any learning run:
# ornith_cam_check.py (counts, memory peaks, timings), then the context-sensitivity probe on Ornith's taps (the same
# protocol as PS's probe on Qwen3-4B: text channel, 120 items, lag 8, 600 steps, lr 1e-4).
CB=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/CB
R=/workspace/camlive/runs/cam_live/cb/bb
SNAP=$CB/snapBB5
S=/workspace/camlive/cam_live/docs/evidence/CB/scripts
cd /workspace/camlive
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock PYTHONPATH=$SNAP/cam_live/src \
  CAM_LIVE_HOME=$CB/home OMP_NUM_THREADS=4 PYTHONHASHSEED=0 HF_HOME=/workspace/.hf_home HF_HUB_OFFLINE=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/chain.log; }
ORNV=/workspace/camlive/.venv_ornith/bin/python
until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge 25000 ]; do sleep 20; done
log "chain25 check start (free $(nvidia-smi --query-gpu=memory.free --format=csv,noheader | head -1))"
nice -n 10 $ORNV $S/ornith_cam_check.py $R/ornith_cam_check.json >> $R/chain.log 2>&1
log "chain25 check end rc=$?"
log "chain25 probe start"
nice -n 10 $ORNV -m cam_live.nn.context_probe --scale real --gpu-lock --n-items 120 --lags 8 --steps 600 --lr 1e-4 \
  --channel text --out $R/probe_ornith.json --set backbone.name=ornith-ai/Ornith-1.5-9B \
  --set backbone.revision=489cb97981b8654bcfcf30ce1f94ed1b62e07b53 --set backbone.loader=qwen3_5 \
  --set 'backbone.lora_targets=["q_proj","v_proj"]' --set 'backbone.lora_targets_linear=["in_proj_qkv"]' >> $R/chain.log 2>&1
log "chain25 probe end rc=$?"
log "chain25 done"
