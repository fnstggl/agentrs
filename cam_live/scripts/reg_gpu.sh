#!/bin/bash
# Browser staging procedure (family REG; eval/regsite.py; docs/MULTISCALE2.md): register on an unfamiliar site,
# publish, observe - live Ornith on one GPU, CAM's actual lifetime weights (live run 10, final checkpoint, read only).
#   reg_gpu.sh GPU ARM [OBJECTIVES] [DECISIONS] [SEED]   ARM = L (current CAM) | P (+ procedure carry-forward) |
#                                          P2 (+ carry-forward with a 160-token reasoning budget per carried step)
# REG_TAG: run-name suffix (a confirmation round next to the pilot). REG_LIVE=1: family REGL (the live objective and
# context, CAM's notes and last reasoning from REG_LIFE); arm SG = subgoal-focused execution, SGp = with a persistent
# focus; REG_NO_NOTES=1: without the carried-notes index (measurement); REG_PORTS=D,W: staging ports (parallel runs)
set -u
GPU=$1; ARM=$2; N=${3:-3}; D=${4:-24}; SEED=${5:-0}; TAG=${REG_TAG:-}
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
  P2) SETS+=(--set 'proc.enabled=true' --set 'proc.think_tokens=160') ;;
  SG) SETS+=(--set 'sg.enabled=true') ;;
  SGp) SETS+=(--set 'sg.enabled=true' --set 'sg.persist=true') ;;   # persistent focus (until SUBGOAL_DONE / ABANDON)
  *) echo "unknown arm $ARM"; exit 2 ;;
esac
mkdir -p $ROOT
exec $PY -m cam_live.eval.regsite run --name reg_${ARM}_s${SEED}${TAG} --root $ROOT --seed $SEED --objectives $N \
    --decisions $D --k 16 --threads 2 --init-from "$LIFE" --init-mode weights "${SETS[@]}" \
    ${REG_LIVE:+--live-context --live-run "$LIFE"} ${REG_NO_NOTES:+--no-notes} ${REG_PORTS:+--ports $REG_PORTS} \
    >> $ROOT/reg_${ARM}_s${SEED}${TAG}.log 2>&1
