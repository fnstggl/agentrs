#!/bin/bash
# EU in-run interference: capture prior inputs (prompt, pieces, learned b, initial-core b) from an agent warm-started
# from LA's Cr2 seed-1 final checkpoint (learning off, Cr2's rule and consequence settings, world 1), then score them
# with base vs learned LoRA / bridge / core conditioning on one Qwen3-4B.
cd /workspace/camlive
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONHASHSEED=0 OMP_NUM_THREADS=4
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock HF_HOME=/workspace/.hf_home
E=/workspace/camlive/runs/cam_live/eu
R=$E/interf2
mkdir -p $R
CK=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/LA/keep/Cr2_s1_final_ckpt
PY=/workspace/camlive/.venv/bin/python
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/chain.log; }
CQ="--set consequence.enabled=true --set consequence.exec_source=true --set consequence.record_cut=3 --set consequence.refresh_steps=4 --set consequence.refresh_lr=0.001 --set consequence.refresh_retain=0.5"
L2="--set agent.selection_rule=calibrated_residual --set la.interactions=true"
log start
EU_CAPTURE=$R/cap_cr2.pkl $PY $E/scripts/eu_interf_capture2.py workshop run --arm CAP2 --base Bp --seed 1 --world-seed 1 \
  --objectives 3 --decisions 8 --cooldown-s 150 --audit-every 1 --root $R --out $R/CAP2.json --init-from $CK \
  --init-mode weights $CQ $L2 --set agent.learning=false > $R/CAP2.log 2>&1
log "capture rc=$?"
rm -rf $R/CAP2_s1/obj*/checkpoints $R/CAP2_s1/agent/learner/promoted
log done
