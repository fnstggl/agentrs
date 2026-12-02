#!/bin/bash
# ACCEL offline profile on GPUs 2,3 (coordinated with CAM REPO SEARCH / multiscale). Usage: run_profile.sh OUT VARIANTS [extra args]
set -u
OUT=$1; VARIANTS=$2; shift 2
cd /workspace/agentrs-wt-accel
export CUDA_VISIBLE_DEVICES=2,3 HF_HUB_OFFLINE=1 HF_HOME=/workspace/agentrs-cache/hf_home PYTHONHASHSEED=0 \
       PYTHONPATH=/workspace/agentrs-wt-accel/cam_live/src TOKENIZERS_PARALLELISM=false
exec /workspace/agentrs/.venv_ornith/bin/python cam_live/scripts/accel_profile.py \
    --src /workspace/agentrs/runs/cam_live/live/discord-100-live-20261201T062427Z --ckpt ckpt_00000288 \
    --work /workspace/agentrs-accel/r8_288 --variants "$VARIANTS" --out "$OUT" "$@"
