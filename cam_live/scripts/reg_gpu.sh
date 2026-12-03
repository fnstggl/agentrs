#!/bin/bash
# Browser staging procedure (family REG; eval/regsite.py; docs/MULTISCALE2.md): register on an unfamiliar site,
# publish, observe - live Ornith on one GPU, CAM's actual lifetime weights (live run 10, final checkpoint, read only).
#   reg_gpu.sh GPU ARM [OBJECTIVES] [DECISIONS]    ARM = L (current CAM) | P (+ procedure carry-forward)
set -u
GPU=$1; ARM=$2; N=${3:-3}; D=${4:-24}
WT=${MS_WT:-/workspace/agentrs-wt-msprocr}
ROOT=$WT/runs/cam_live/reg/gpu
LIFE=${REG_LIFE:-/workspace/agentrs/runs/cam_live/live/discord-100-live-20261202T204943Z}
export HF_HUB_OFFLINE=1 HF_HOME=/workspace/agentrs-cache/hf_home CAM_LIVE_HOME=$WT/runs/cam_live PYTHONHASHSEED=0 \
       PYTHONPATH=$WT/cam_live/src CAM_LIVE_EVAL_COMMIT=$(git -C $WT rev-parse --short HEAD) CUDA_VISIBLE_DEVICES=$GPU \
       OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=/workspace/agentrs/.venv_ornith/bin/python
SETS=(--set 'lcl.enabled=true' --set 'agent.selection_rule="lcl"' --set 'lcl.steps_per_decision=3')
case "$ARM" in
  L) ;;
  P) SETS+=(--set 'proc.enabled=true') ;;
  *) echo "unknown arm $ARM"; exit 2 ;;
esac
mkdir -p $ROOT
exec $PY -m cam_live.eval.regsite run --name reg_${ARM}_s0 --root $ROOT --seed 0 --objectives $N --decisions $D --k 16 \
    --threads 2 --init-from "$LIFE" --init-mode weights "${SETS[@]}" >> $ROOT/reg_${ARM}_s0.log 2>&1
