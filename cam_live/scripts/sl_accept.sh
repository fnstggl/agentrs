#!/bin/bash
# LCL acceptance experiment on ServiceLab with the real agent and live Ornith (directive 2026-11-30 §7, §9).
#   sl_accept.sh learn  GPU WORLD ARM        ARM = L (LCL learning) | NL (identical, no persistent updates) | A (frozen
#                                            Ornith acting directly); 4 train features x 2 passes, 16 decisions each
#   sl_accept.sh eval   GPU WORLD ARM INIT   (ARM E|F|A, or EH|FH|AH with earlier objectives in the prompt) held-out features (weights-only start from INIT), learning, experiments
#                                            and probes off, learned influence fixed at full authority
# Resumable (--resume): a job restarted after an interruption continues at its next objective.
#
# Integrity (2026-12-03, LCL re-validation, docs/LCL.md "Re-validation"):
#   * every arm with a start checkpoint starts from an explicit checkpoint DIRECTORY (never a run directory resolved
#     to whichever checkpoint is newest), checked before anything is built against SL_INIT_EXPECT (space separated:
#     decisions=N | objectives=N | <group>=<hash prefix>). learn L / NL: m73.6 = ckpt_00000095, decisions=88 by
#     default; eval E / EH refuse to run without SL_INIT_EXPECT (e.g. "objectives=8").
#   * learn arms keep the checkpoints after objectives SL_KEEP (default 0,3,7: after the first objective, after one
#     pass over the training features, final) as agent_checkpoint_objNN (+ .provenance.json); the runtime's own
#     per-objective checkpoints are recorded (hashes) and pruned.
#   * the code is the checkout this script lives in (CODE); runs, Ornith's venv and CAM's lifetime state stay under
#     REPO. SL_NAME overrides the run name (several E arms from different checkpoints: eval_E1, eval_E4, eval_E8).
set -u
MODE=$1; GPU=$2; WORLD=$3; ARM=$4; INIT=${5:-}
REPO=/workspace/agentrs
CODE=$(cd "$(dirname "$0")/../.." && pwd)
ROOT=${SL_ROOT:-$REPO/runs/cam_live/sl/main}
LIFE=${SL_LIFE:-$REPO/runs/cam_live/live/discord-100-planning-20261129T213850Z/checkpoints/ckpt_00000095}   # m73.6
export CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 HF_HOME=/workspace/agentrs-cache/hf_home \
       CAM_LIVE_HOME=$REPO/runs/cam_live PYTHONHASHSEED=0 PYTHONPATH=$CODE/cam_live/src \
       CAM_LIVE_EVAL_COMMIT=$(git -C $CODE rev-parse --short HEAD)
PY=$REPO/.venv_ornith/bin/python
LCL=(--set 'lcl.enabled=true' --set 'agent.selection_rule="lcl"' --set 'lcl.steps_per_decision=3')
mkdir -p "$ROOT/w$WORLD"
case "$MODE:$ARM" in
  learn:L|learn:L2)  EXTRA=("${LCL[@]}"); BASE=C; INIT=$LIFE; EXPECT=${SL_INIT_EXPECT:-decisions=88} ;;
  learn:NL) EXTRA=("${LCL[@]}" --set 'agent.learning=false'); BASE=C; INIT=$LIFE; EXPECT=${SL_INIT_EXPECT:-decisions=88} ;;
  learn:A)  EXTRA=(); BASE=A; INIT= ;;
  eval:A|eval:AH)   EXTRA=(); BASE=A; INIT= ;;
  eval:*)   EXTRA=("${LCL[@]}" --set 'agent.learning=false' --set 'lcl.explore_rate=0.0' --set 'lcl.alpha_fixed=4.0'
                   --set 'lcl.intent_fixed=1.0'); BASE=C; EXPECT=${SL_INIT_EXPECT:-} ;;
esac
FROM=()
if [ -n "$INIT" ]; then
  if [ ! -f "$INIT/MANIFEST.json" ]; then echo "$MODE $ARM: start must be a checkpoint directory (got '$INIT')" >&2; exit 2; fi
  case "$MODE:$ARM" in eval:E*) if [ -z "$EXPECT" ]; then
      echo "eval $ARM: set SL_INIT_EXPECT (e.g. objectives=8) so the intended checkpoint is checked" >&2; exit 2; fi ;; esac
  FROM=(--init-from "$INIT" --init-mode weights --init-explicit)
  for x in $EXPECT; do FROM+=(--init-expect "$x"); done
fi
# arms ending in H (AH, EH, FH): the same arm with the agent's own records of its EARLIER objectives in the prompt
# (digest block past_objectives; the stronger in-context baseline reported by the CAM Reuse session, 2026-11-30)
case "$ARM" in AH|EH|FH) EXTRA+=(--set 'agent.proposer_past_objectives_chars=6000') ;; esac
if [ "$MODE" = learn ]; then FEATS="user login,full-text search,file uploads,background jobs"; PASSES=2
elif [ "$WORLD" = 0 ]; then FEATS="page caching,https access,public website,order history"; PASSES=${SL_PASSES:-2}
else FEATS="user login,full-text search,file uploads,background jobs"; PASSES=${SL_PASSES:-1}; fi   # other mechanics
KEEP=(); [ "$MODE" = learn ] && KEEP=(--keep-checkpoints "${SL_KEEP:-0,3,7}")
NAME=${SL_NAME:-${MODE}_${ARM}}
exec $PY -m cam_live.eval.servicelab run --name "$NAME" --root "$ROOT/w$WORLD" --world "$WORLD" --base $BASE \
    --features "$FEATS" --passes $PASSES --decisions ${SL_DECISIONS:-16} --resume "${FROM[@]}" "${EXTRA[@]}" \
    "${KEEP[@]}" --prune-runtime-checkpoints >> "$ROOT/w$WORLD/$NAME.log" 2>&1
