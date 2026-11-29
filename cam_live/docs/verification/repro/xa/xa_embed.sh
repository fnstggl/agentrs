#!/bin/bash
# XA GPU job 1: Ornith-1.5-9B embeddings (LoRA at zero, CAM's qwen3_5 tap path) of every text of the XA datasets
# (live attempts 5 / 6-snapshot, LA's workshop runs7 / runs10 stores) plus the 26 feasible workshop action renders,
# added to EU's Ornith cache. One hold of the shared GPU lock (eu_embed.py takes it; <= 840 s), memory freed before
# release.
set -u
X=/workspace/camlive/runs/cam_live/xa
C=$X/code_c78b1b26/cam_live
export PYTHONPATH=$C/src:$C/docs/evidence/EU/scripts HF_HUB_OFFLINE=1 HF_HOME=/workspace/.hf_home PYTHONHASHSEED=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock
export EU_SET='backbone.name=ornith-ai/Ornith-1.5-9B;backbone.revision=489cb97981b8654bcfcf30ce1f94ed1b62e07b53;backbone.loader=qwen3_5;backbone.lora_targets=["q_proj","v_proj"];backbone.lora_targets_linear=["in_proj_qkv"];nn.max_prompt_tokens=16384'
mkdir -p $X/ds_extra
/workspace/camlive/.venv_ornith/bin/python - <<PY
import pickle
S=("S1","S2","S3","S4","S5"); R=("R1","R2","R3","R4")
r=[f'intervention:api:workshop.run({{"recipe": "{x}", "station": "{s}"}}) -> ' for s in S for x in R]
r+=[f'intervention:api:workshop.inspect({{"station": "{s}"}}) -> ' for s in S]+['intervention:api:workshop.ledger({}) -> ']
pickle.dump({"name":"ws_actions","rows":[],"items":{i:{"text":t} for i,t in enumerate(r)}}, open("$X/ds_extra/ws_actions.pkl","wb"))
print(len(r),"renders")
PY
cd $X
EU_MIN_FREE_GB=21 EU_MEM_WAIT_S=240 EU_EMBED_BS=32 /workspace/camlive/.venv_ornith/bin/python $C/docs/evidence/EU/scripts/eu_embed.py \
  $X/ds,$X/ds_extra $X/emb_cache_xa.pt /workspace/camlive/runs/cam_live/eu/ornith/emb_cache_ornith_all2.pt
