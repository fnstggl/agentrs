#!/bin/bash
# LCL acceptance experiment on ServiceLab with the real agent and live Ornith (directive 2026-11-30 §7, §9), and the
# superlearner arms (docs/SUPERLEARNER.md §5).
#   sl_accept.sh learn  GPU WORLD ARM        ARM = L (LCL learning) | NL (identical, no persistent updates) | A (frozen
#                                            Ornith acting directly) | S (superlearner learning: configs/
#                                            cam_live_superlearner.yaml) | S0 (S with search off: no pi_S, the actor
#                                            learns by prior distillation only); 4 train features x 2 passes, 16
#                                            decisions each
#   sl_accept.sh eval   GPU WORLD ARM INIT   (ARM E|F|A, or EH|FH|AH with earlier objectives in the prompt) held-out features (weights-only start from INIT), learning, experiments
#                                            and probes off, learned influence fixed at full authority;
#                                            ES (ESH): the superlearner's held-out arm (INIT = its learn_S checkpoint),
#                                            pi_S in the ordinary policy at fixed weight 1 (superlearner.w_fixed);
#                                            ESG: the superlearner as designed (pi_S's weight from its own betting
#                                            test; the actor's slots and memory in the offer);
#                                            CS / CF: independence arms (Ornith gives embeddings only:
#                                            agent.use_backbone=false), the superlearner at w_fixed 1
# Resumable (--resume): a job restarted after an interruption continues at its next objective.
# Environment: SL_ROOT (where the runs go), SL_CODE (the checkout whose code runs; default: the one this script is
# in), SL_HOME (CAM_LIVE_HOME), SL_DECISIONS, SL_PASSES.
set -u
MODE=$1; GPU=$2; WORLD=$3; ARM=$4; INIT=${5:-}
REPO=/workspace/agentrs
CODE=${SL_CODE:-$(cd "$(dirname "$0")/../.." && pwd)}
ROOT=${SL_ROOT:-$REPO/runs/cam_live/sl/main}
LIFE=$REPO/runs/cam_live/live/discord-100-planning-20261129T213850Z       # CAM's lifetime state m73.6
export CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 HF_HOME=/workspace/agentrs-cache/hf_home \
       CAM_LIVE_HOME=${SL_HOME:-$REPO/runs/cam_live} PYTHONHASHSEED=0 PYTHONPATH=$CODE/cam_live/src \
       CAM_LIVE_EVAL_COMMIT=$(git -C $CODE rev-parse --short HEAD)
PY=$REPO/.venv_ornith/bin/python
LCL=(--set 'lcl.enabled=true' --set 'agent.selection_rule="lcl"' --set 'lcl.steps_per_decision=3')
SL=(--config "$CODE/cam_live/configs/cam_live_superlearner.yaml")
EVAL=(--set 'agent.learning=false' --set 'lcl.explore_rate=0.0' --set 'lcl.alpha_fixed=4.0' --set 'lcl.intent_fixed=1.0')
# the superlearner's held-out arms: its information-gain exploration slots off as LCL's experiments are (review
# 2026-12-01: otherwise their offers differ from arm E's by exploration, not by the learned actor / search / memory)
SLEVAL=(--set 'superlearner.explore_slots=0')
mkdir -p "$ROOT/w$WORLD"
case "$MODE:$ARM" in
  learn:L|learn:L2)  EXTRA=("${LCL[@]}"); BASE=C; FROM=(--init-from "$LIFE" --init-mode weights) ;;
  learn:NL) EXTRA=("${LCL[@]}" --set 'agent.learning=false'); BASE=C; FROM=(--init-from "$LIFE" --init-mode weights) ;;
  learn:S|learn:S2)  EXTRA=("${SL[@]}" "${LCL[@]}"); BASE=C; FROM=(--init-from "$LIFE" --init-mode weights) ;;
  learn:S0) EXTRA=("${SL[@]}" "${LCL[@]}" --set 'superlearner.search=false'); BASE=C
            FROM=(--init-from "$LIFE" --init-mode weights) ;;
  learn:A)  EXTRA=(); BASE=A; FROM=() ;;
  eval:A|eval:AH)   EXTRA=(); BASE=A; FROM=() ;;
  eval:ES|eval:ESH) EXTRA=("${SL[@]}" "${LCL[@]}" "${EVAL[@]}" "${SLEVAL[@]}" --set 'superlearner.w_fixed=1.0'); BASE=C
                    FROM=(--init-from "$INIT" --init-mode weights) ;;
  eval:ESG)        EXTRA=("${SL[@]}" "${LCL[@]}" "${EVAL[@]}" "${SLEVAL[@]}"); BASE=C       # as designed: pi_S's
                    FROM=(--init-from "$INIT" --init-mode weights) ;;   # weight earned by its own test (none yet held out)
  eval:CS|eval:CF)  EXTRA=("${SL[@]}" "${LCL[@]}" "${EVAL[@]}" "${SLEVAL[@]}" --set 'superlearner.w_fixed=1.0'
                         --set 'agent.use_backbone=false'); BASE=C; FROM=(--init-from "$INIT" --init-mode weights) ;;
  eval:*)   EXTRA=("${LCL[@]}" "${EVAL[@]}"); BASE=C; FROM=(--init-from "$INIT" --init-mode weights) ;;
esac
# arms ending in H (AH, EH, FH, ESH): the same arm with the agent's own records of its EARLIER objectives in the prompt
# (digest block past_objectives; the stronger in-context baseline reported by the CAM Reuse session, 2026-11-30)
case "$ARM" in AH|EH|FH|ESH) EXTRA+=(--set 'agent.proposer_past_objectives_chars=6000') ;; esac
if [ "$MODE" = learn ]; then FEATS="user login,full-text search,file uploads,background jobs"; PASSES=2
elif [ "$WORLD" = 0 ]; then FEATS="page caching,https access,public website,order history"; PASSES=${SL_PASSES:-2}
else FEATS="user login,full-text search,file uploads,background jobs"; PASSES=${SL_PASSES:-1}; fi   # other mechanics
NAME=${MODE}_${ARM}
exec $PY -m cam_live.eval.servicelab run --name "$NAME" --root "$ROOT/w$WORLD" --world "$WORLD" --base $BASE \
    --features "$FEATS" --passes $PASSES --decisions ${SL_DECISIONS:-16} --resume "${FROM[@]}" "${EXTRA[@]}" \
    >> "$ROOT/w$WORLD/$NAME.log" 2>&1
