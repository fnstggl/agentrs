#!/bin/bash
# XA GPU job 2: the texts the model asks for beyond EU's extract (query texts "metric: description", the Ornith
# workshop run's records), Ornith-1.5-9B, LoRA at zero; base = emb_cache_xa.pt. One hold of the shared lock.
set -u
X=/workspace/camlive/runs/cam_live/xa
C=$X/code_c78b1b26/cam_live
export PYTHONPATH=$C/src:$C/docs/evidence/EU/scripts HF_HUB_OFFLINE=1 HF_HOME=/workspace/.hf_home PYTHONHASHSEED=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock
export EU_SET='backbone.name=ornith-ai/Ornith-1.5-9B;backbone.revision=489cb97981b8654bcfcf30ce1f94ed1b62e07b53;backbone.loader=qwen3_5;backbone.lora_targets=["q_proj","v_proj"];backbone.lora_targets_linear=["in_proj_qkv"];nn.max_prompt_tokens=16384'
cd $X
EU_MIN_FREE_GB=21 EU_MEM_WAIT_S=240 EU_EMBED_BS=32 /workspace/camlive/.venv_ornith/bin/python $C/docs/evidence/EU/scripts/eu_embed.py \
  $X/ds,$X/ds_extra,$X/ds_extra2 $X/emb_cache_xa2.pt $X/emb_cache_xa.pt
