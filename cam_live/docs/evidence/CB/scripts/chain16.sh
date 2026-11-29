#!/bin/bash
# BB / Workstream A: Nanbeige4.2-3B offline on the same prompts, in its own experiment venv (transformers 4.57.6;
# the model's reviewed custom code at the pinned revision; python -I), same variants and budgets as Ornith.
R=/workspace/camlive/runs/cam_live/cb/bb
S=/workspace/camlive/cam_live/docs/evidence/CB/scripts/bb_offline.py
while pgrep -f "^/bin/bash ./chain15.sh" >/dev/null; do sleep 20; done
cd /tmp
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock OMP_NUM_THREADS=4 HF_HOME=/workspace/.hf_home \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wait_mem() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$1" ]; do sleep 30; done; }
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/chain.log; }
wait_mem 10000
log "gen nanbeige"
nice -n 10 /workspace/camlive/.venv_nanbeige/bin/python -I $S gen $R/prompts.jsonl --model Nanbeige/Nanbeige4.2-3B \
  --revision b82e54bd609793562a75cbf9337970a93369eab5 --remote-code --out $R/gens_nanbeige.jsonl \
  --variants base,native,native_think,think --seq-samples >> $R/chain.log 2>&1
log "gen end rc=$? nanbeige"
log "chain16 done"
