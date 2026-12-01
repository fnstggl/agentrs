#!/bin/bash
# Run third-party learner code with no credentials in its environment (spec section 14): a minimal, explicit
# environment (no GitHub / Vast / HF tokens), the workstream's own HOME and caches, and the given venv's python.
# usage: run_isolated.sh <venv-name> <script.py> [args...]
set -euo pipefail
VENV="$1"; shift
CAM_NUM_HOME="${CAM_NUM_HOME:-/workspace/cam-num}"
exec env -i \
  PATH="$CAM_NUM_HOME/venvs/$VENV/bin:/usr/local/cuda/bin:/usr/bin:/bin" \
  HOME="$CAM_NUM_HOME/home" \
  CAM_NUM_HOME="$CAM_NUM_HOME" \
  HF_HOME="$CAM_NUM_HOME/hf_home" HF_HUB_OFFLINE=1 \
  WANDB_MODE=disabled WANDB_DIR="$CAM_NUM_HOME/home/wandb" \
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
  CUDA_MPS_PIPE_DIRECTORY="${CUDA_MPS_PIPE_DIRECTORY:-$CAM_NUM_HOME/mps/pipe}" \
  CRUCIBLE_CACHE="$CAM_NUM_HOME/data/crucible_cache" \
  OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" \
  PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore \
  "$CAM_NUM_HOME/venvs/$VENV/bin/python" "$@"
