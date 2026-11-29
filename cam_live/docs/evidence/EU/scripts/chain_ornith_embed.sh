#!/bin/bash
# EU job 2, part available before BB's Ornith checkpoint: every existing text record (Qwen-era live + staging stores,
# LA's workshop stores) embedded with Ornith-1.5-9B (LoRA at zero, tap calibration of the qwen3_5 path), then the
# consequence-head rotation on the live runs (same recipe, arms and seeds as on Qwen3-4B: held out by run).
cd /workspace/camlive
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONHASHSEED=0 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock HF_HOME=/workspace/.hf_home
E=/workspace/camlive/runs/cam_live/eu
S=$E/scripts
O=$E/ornith
mkdir -p $O
export EU_SET='backbone.name=ornith-ai/Ornith-1.5-9B;backbone.revision=489cb97981b8654bcfcf30ce1f94ed1b62e07b53;backbone.loader=qwen3_5;backbone.lora_targets=["q_proj","v_proj"];backbone.lora_targets_linear=["in_proj_qkv"];nn.max_prompt_tokens=16384'
log() { echo "$(date -u +%H:%M:%S) $*" >> $O/chain.log; }
wait_mem() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$1" ]; do sleep 30; done; }
while pgrep -f eu_interf_score.py > /dev/null; do sleep 20; done      # one big model of EU's at a time
# Ornith (~19 GB): queue on the lock, then wait up to 180 s with it held for 21 GB free (the other tenants offload
# 120 s after losing the lock); otherwise the lock is released, logged and the pass retried
for try in $(seq 1 20); do
  log "embed try $try"
  EU_MIN_FREE_GB=${EU_MIN_FREE_GB:-21} EU_EMBED_BS=${EU_EMBED_BS:-64} PYTHONPATH=/workspace/camlive/cam_live/src /workspace/camlive/.venv_ornith/bin/python \
    $S/eu_embed.py $E/ds,$E/ds_la $O/emb_cache_ornith.pt >> $O/embed.log 2>&1
  rc=$?; log "embed rc=$rc"
  [ $rc -eq 0 ] && break
  sleep 60
done
[ -f $O/emb_cache_ornith.pt ] || { log "no Ornith cache"; exit 1; }
log "rotate live (Ornith embeddings)"
/workspace/camlive/.venv/bin/python $S/eu_rotate.py --seeds 0,1,2 --cache $O/emb_cache_ornith.pt \
  --out $O/rotate_live_orn.json > $O/rotate_live_orn.log 2>&1
log "rotate rc=$?"
log "done"
