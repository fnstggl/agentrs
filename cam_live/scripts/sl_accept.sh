#!/bin/bash
# LCL acceptance experiment on ServiceLab with the real agent and live Ornith (directive 2026-11-30 §7, §9).
#   sl_accept.sh learn  GPU WORLD ARM        ARM = L (LCL learning) | NL (identical, no persistent updates) | A (frozen
#                                            Ornith acting directly); 4 train features x 2 passes, 16 decisions each
#   sl_accept.sh eval   GPU WORLD ARM INIT   (ARM E|F|A, or EH|FH|AH with earlier objectives in the prompt) held-out features (weights-only start from INIT), learning, experiments
#                                            and probes off, learned influence fixed at full authority
# Resumable (--resume): a job restarted after an interruption continues at its next objective.
set -u
MODE=$1; GPU=$2; WORLD=$3; ARM=$4; INIT=${5:-}
REPO=/workspace/agentrs
ROOT=${SL_ROOT:-$REPO/runs/cam_live/sl/main}
LIFE=$REPO/runs/cam_live/live/discord-100-planning-20261129T213850Z       # CAM's lifetime state m73.6
export CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 HF_HOME=/workspace/agentrs-cache/hf_home \
       CAM_LIVE_HOME=$REPO/runs/cam_live PYTHONHASHSEED=0 PYTHONPATH=$REPO/cam_live/src \
       CAM_LIVE_EVAL_COMMIT=$(git -C $REPO rev-parse --short HEAD)
PY=$REPO/.venv_ornith/bin/python
LCL=(--set 'lcl.enabled=true' --set 'agent.selection_rule="lcl"' --set 'lcl.steps_per_decision=3')
mkdir -p "$ROOT/w$WORLD"
case "$MODE:$ARM" in
  learn:L|learn:L2)  EXTRA=("${LCL[@]}"); BASE=C; FROM=(--init-from "$LIFE" --init-mode weights) ;;
  learn:NL) EXTRA=("${LCL[@]}" --set 'agent.learning=false'); BASE=C; FROM=(--init-from "$LIFE" --init-mode weights) ;;
  learn:A)  EXTRA=(); BASE=A; FROM=() ;;
  eval:A|eval:AH)   EXTRA=(); BASE=A; FROM=() ;;
  eval:*)   EXTRA=("${LCL[@]}" --set 'agent.learning=false' --set 'lcl.explore_rate=0.0' --set 'lcl.alpha_fixed=4.0'
                   --set 'lcl.intent_fixed=1.0'); BASE=C; FROM=(--init-from "$INIT" --init-mode weights) ;;
esac
# arms ending in H (AH, EH, FH): the same arm with the agent's own records of its EARLIER objectives in the prompt
# (digest block past_objectives; the stronger in-context baseline reported by the CAM Reuse session, 2026-11-30)
case "$ARM" in AH|EH|FH) EXTRA+=(--set 'agent.proposer_past_objectives_chars=2400') ;; esac
if [ "$MODE" = learn ]; then FEATS="user login,full-text search,file uploads,background jobs"; PASSES=2
elif [ "$WORLD" = 0 ]; then FEATS="page caching,https access,public website,order history"; PASSES=${SL_PASSES:-2}
else FEATS="user login,full-text search,file uploads,background jobs"; PASSES=${SL_PASSES:-1}; fi   # other mechanics
NAME=${MODE}_${ARM}
exec $PY -m cam_live.eval.servicelab run --name "$NAME" --root "$ROOT/w$WORLD" --world "$WORLD" --base $BASE \
    --features "$FEATS" --passes $PASSES --decisions ${SL_DECISIONS:-16} --resume "${FROM[@]}" "${EXTRA[@]}" \
    >> "$ROOT/w$WORLD/$NAME.log" 2>&1
