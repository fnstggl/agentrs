#!/bin/bash
# Focused validation of the multiscale strategic level with the actual CAM Live architecture (live Ornith-1.5-9B,
# CAM's lifetime weights m73.6, the real runtime) on ServiceLab-Strategic world 0, one GPU, arms in sequence:
#   smoke (MS, 1 objective, 4 decisions: the backbone's deliberation path), learn L, learn MS, eval L, eval MS,
#   eval MSF (the strategic mechanism with the pre-learning weights m73.6), then learn MS0 / eval MS0 if time allows.
#   ms_gpu_chain.sh GPU
set -u
GPU=$1
WT=/workspace/agentrs-wt-multiscale
S=$WT/cam_live/scripts/ms_accept.sh
R=$WT/runs/cam_live/ms/gpu/w0
mkdir -p $R
export MS_PASSES=${MS_PASSES:-2} MS_EVAL_PASSES=${MS_EVAL_PASSES:-2}
log() { echo "$(date -u +%FT%TZ) $*" >> $R/chain.log; }
log "chain start on GPU $GPU ($(git -C $WT rev-parse --short HEAD))"
MS_PASSES=1 MS_DECISIONS=4 MS_TAG=_smoke bash $S learn $GPU 0 MS 0; log "smoke rc=$?"
for A in L MS; do bash $S learn $GPU 0 $A 0; log "learn $A rc=$?"; done
for A in L MS; do bash $S eval $GPU 0 $A $R/learn_${A}_s0/agent_checkpoint 0; log "eval $A rc=$?"; done
bash $S eval $GPU 0 MSF life 0; log "eval MSF rc=$?"
bash $S learn $GPU 0 MS0 0; log "learn MS0 rc=$?"
bash $S eval $GPU 0 MS0 $R/learn_MS0_s0/agent_checkpoint 0; log "eval MS0 rc=$?"
log "chain done"
