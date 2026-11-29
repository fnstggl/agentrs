#!/bin/bash
# XA stage 7 (Ornith's own candidate generation in the controlled workshop): one short full-size CAM-on-Ornith
# workshop run with live attempt 6's configuration (configs/ornith_live6.yaml over cam_live.yaml, as --set
# overrides), warm-started (weights) from attempt 5's final checkpoint; world 0, cooldown 150 s, 2 objectives x 12
# decisions, prompts kept. The runner's GpuLease takes the shared lock itself (<= 840 s per hold).
set -u
X=/workspace/camlive/runs/cam_live/xa
C=$X/code_c78b1b26/cam_live
export PYTHONPATH=$C/src HF_HUB_OFFLINE=1 HF_HOME=/workspace/.hf_home PYTHONHASHSEED=0
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $X
SETS=(
 'backbone.name=ornith-ai/Ornith-1.5-9B' 'backbone.revision=489cb97981b8654bcfcf30ce1f94ed1b62e07b53'
 'backbone.loader=qwen3_5' 'backbone.lora_targets=["q_proj","v_proj"]' 'backbone.lora_targets_linear=["in_proj_qkv"]'
 'nn.max_prompt_tokens=16384'
 'agent.selection_rule=calibrated_residual' 'agent.proposer_format=native' 'agent.proposer_think_tokens=512'
 'agent.proposer_page_text_chars=1500' 'agent.proposer_read_text_chars=4000' 'agent.proposer_digest_exclude=metric'
 'agent.proposer_tool_reach=true' 'agent.keep_prompts=true'
 'la.interactions=true' 'la.prior_pool=generated' 'la.prior_strength=1.0' 'la.follow_temperature=0.5' 'la.sharpen_level=class'
 'consequence.enabled=true' 'consequence.exec_source=true' 'consequence.record_cut=3' 'consequence.refresh_steps=4'
 'consequence.refresh_lr=0.001' 'consequence.refresh_retain=0.5'
)
ARGS=()
for s in "${SETS[@]}"; do ARGS+=(--set "$s"); done
if [ "${DRY:-0}" = 1 ]; then
  /workspace/camlive/.venv_ornith/bin/python - "${SETS[@]}" <<'PY'
import sys, json
from cam_live.eval.competence import arm_config
cfg = arm_config("Bp", 0, real=True, sets=sys.argv[1:])
print(cfg.backbone.name, cfg.backbone.loader, cfg.backbone.lora_targets, cfg.backbone.lora_targets_linear)
print({k: cfg.sections["agent"].get(k) for k in ("selection_rule","proposer_format","proposer_think_tokens","proposer_tool_reach","keep_prompts","proposer_digest_exclude","proposer_page_text_chars","proposer_read_text_chars")})
print(cfg.sections.get("la"), cfg.sections.get("consequence"))
print("nn", getattr(cfg, "nn", None) and getattr(cfg.nn, "max_prompt_tokens", None), cfg.sections.get("nn"))
PY
  exit $?
fi
/workspace/camlive/.venv_ornith/bin/python /workspace/camlive/cam_live/docs/verification/repro/xa/xa_lease_wait.py run --arm XAo --base Bp --seed 0 --world-seed 0 \
  --objectives 2 --decisions 12 --audit-every 1 --cooldown-s 150 --lease-hold-s 840 \
  --root $X/ws_ornith --out $X/ws_ornith/XAo_s0.json \
  --init-from /workspace/camlive/runs/cam_live/live/discord-100-planning-20261129T131315Z/checkpoints/ckpt_00000064 \
  --init-mode weights "${ARGS[@]}"
