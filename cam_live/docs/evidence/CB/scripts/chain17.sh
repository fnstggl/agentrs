#!/bin/bash
# BB: one short Ornith timing on the reference linear-attention path (operator decision on fla pending)
R=/workspace/camlive/runs/cam_live/cb/bb
while pgrep -f "^/bin/bash ./chain1[568].sh" >/dev/null; do sleep 20; done
cd /workspace/camlive/cam_live/docs/evidence/CB/scripts
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock OMP_NUM_THREADS=4 HF_HOME=/workspace/.hf_home \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge 21000 ]; do sleep 30; done
echo "$(date -u +%H:%M:%S) ornith timing" >> $R/chain.log
nice -n 10 /workspace/camlive/.venv/bin/python ornith_timing.py >> $R/chain.log 2>&1
echo "$(date -u +%H:%M:%S) chain17 done rc=$?" >> $R/chain.log
