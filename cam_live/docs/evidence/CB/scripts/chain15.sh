#!/bin/bash
# BB / Workstream A: the dumped decision-time prompts offline to the operator's candidate Ornith-1.5-9B (CAM format
# with thinking off / on, its native tool-call format off / on), Qwen3-4B in its native format, and the same-family
# controls Qwen3-8B (base) and Qwen3-1.7B. Same token budgets for every model (bb_offline.GEN).
CB=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/CB
R=/workspace/camlive/runs/cam_live/cb/bb
S=/workspace/camlive/cam_live/docs/evidence/CB/scripts/bb_offline.py
cd /workspace/camlive
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock OMP_NUM_THREADS=4 HF_HOME=/workspace/.hf_home \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wait_mem() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$1" ]; do sleep 30; done; }
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/chain.log; }
gen() { log "gen $*"; nice -n 10 .venv/bin/python $S gen $R/prompts.jsonl "$@" >> $R/chain.log 2>&1; log "gen end rc=$?"; }
wait_mem 21000
gen --model ornith-ai/Ornith-1.5-9B --revision 489cb97981b8654bcfcf30ce1f94ed1b62e07b53 --out $R/gens_ornith.jsonl \
  --variants base,native,native_think,think
wait_mem 15000
gen --model Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c --out $R/gens_4b.jsonl \
  --variants native,native_think
wait_mem 21000
gen --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --out $R/gens_8b.jsonl --variants base
wait_mem 8000
gen --model Qwen/Qwen3-1.7B --out $R/gens_1b7.jsonl --variants base,think
log "chain15 done"
