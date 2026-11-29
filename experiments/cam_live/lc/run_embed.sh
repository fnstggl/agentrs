#!/bin/bash
# LC: Ornith embedding + prior job from the frozen code copy (one GPU-lock hold, retried if memory is short)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONHASHSEED=0 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock HF_HOME=/workspace/.hf_home
L=/workspace/camlive/runs/cam_live/lc
C=$L/code_72207a32/cam_live
for try in $(seq 1 12); do
  echo "$(date -u +%H:%M:%S) try $try" >> $L/emb/chain.log
  PYTHONPATH=$C/src:$C/scripts /workspace/camlive/.venv_ornith/bin/python $C/scripts/lc_embed.py $L/emb --worlds 0-31 \
     --config $C/configs/lc_cycle.yaml >> $L/emb/embed.log 2>&1
  rc=$?; echo "$(date -u +%H:%M:%S) rc=$rc" >> $L/emb/chain.log
  [ $rc -eq 0 ] && break
  sleep 60
done
