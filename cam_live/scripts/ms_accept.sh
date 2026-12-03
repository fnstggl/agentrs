#!/bin/bash
# Multiscale strategic level (docs/MULTISCALE.md): three-arm comparison on ServiceLab-Strategic (family SLS).
#   ms_accept.sh learn DEV WORLD ARM [SEED]          ARM = L (current CAM: LCL) | MS0 (strategic level, strategic
#                                                    learning off) | MS (strategic level with learning) | MSh (its
#                                                    heads-only variant: no strategic gradient into the shared core,
#                                                    no strategy-conditioned LCL values)
#   ms_accept.sh eval  DEV WORLD ARM INIT [SEED]     held-out features, weights-only start from INIT; learning,
#                                                    experiments and probes off; learned influence at full authority
#                                                    (ARM MSF / LF with INIT fresh|life: the pre-learning weights)
# DEV = cpu (debug-scale agent, no backbone generation: the lightweight phase) or a GPU index (live Ornith, CAM's
# lifetime weights m73.6: the focused validation). Resumable (--resume).
set -u
MODE=$1; DEV=$2; WORLD=$3; ARM=$4
if [ "$MODE" = eval ]; then INIT=$5; SEED=${6:-0}; else INIT=""; SEED=${5:-0}; fi
WT=${MS_WT:-/workspace/agentrs-wt-multiscale}
ROOT=${MS_ROOT:-$WT/runs/cam_live/ms}
LIFE=/workspace/agentrs/runs/cam_live/live/discord-100-planning-20261129T213850Z       # CAM's lifetime state m73.6
export HF_HUB_OFFLINE=1 HF_HOME=/workspace/agentrs-cache/hf_home CAM_LIVE_HOME=$WT/runs/cam_live PYTHONHASHSEED=0 \
       PYTHONPATH=$WT/cam_live/src CAM_LIVE_EVAL_COMMIT=$(git -C $WT rev-parse --short HEAD)
PY=/workspace/agentrs/.venv_ornith/bin/python
LCL=(--set 'lcl.enabled=true' --set 'agent.selection_rule="lcl"' --set 'lcl.steps_per_decision=3')
if [ "$DEV" = cpu ]; then
  export CUDA_VISIBLE_DEVICES=; DEVARGS=(--cpu --threads ${MS_THREADS:-4} --set 'agent.use_backbone=false'); K=64
  SUB=cpu; FROM=()
else
  export CUDA_VISIBLE_DEVICES=$DEV; DEVARGS=(); K=16; SUB=gpu; FROM=(--init-from "$LIFE" --init-mode weights)
fi
case "$ARM" in
  L)   ARMSET=() ;;
  MS0) ARMSET=(--set 'ms.enabled=true' --set 'ms.learn=false') ;;
  MS|MSF)  ARMSET=(--set 'ms.enabled=true') ;;
  MSh) ARMSET=(--set 'ms.enabled=true' --set 'ms.train_core=false' --set 'ms.condition_values=false') ;;
  MSn) ARMSET=(--set 'ms.enabled=true' --set 'ms.learn=false') ;;   # eval: MS's weights, strategic network off
  LF)  ARMSET=() ;;
  # generation 2 (docs/MULTISCALE2.md): MS2u improved mechanism, nothing learned (bootstrap only); MS2 with lifetime
  # learning (statistical delays / milestones, strategic network, authority from the policy test); MS2g MS2u without
  # the information gate; MS2s MS2u with generation 1's tool-family focus only (no gate, no exec split, no suspend)
  MS2u|MS2n) ARMSET=(--set 'ms.enabled=true' --set 'ms.gen=2' --set 'ms.learn=false') ;;   # MS2n: eval, MS2's
                                                       # weights with the bootstrap's strategic decisions
  MS2|MS2F)  ARMSET=(--set 'ms.enabled=true' --set 'ms.gen=2') ;;
  MS2g) ARMSET=(--set 'ms.enabled=true' --set 'ms.gen=2' --set 'ms.learn=false' --set 'ms.info_gate=false') ;;
  # with causal strategies from the debug-scale stand-in proposer (family SLC only): unlearned / learning
  MS2us) ARMSET=(--set 'ms.enabled=true' --set 'ms.gen=2' --set 'ms.learn=false' --set 'ms.gen2_sim=true') ;;
  MS2s|MS2sF) ARMSET=(--set 'ms.enabled=true' --set 'ms.gen=2' --set 'ms.gen2_sim=true') ;;
  MS2sn) ARMSET=(--set 'ms.enabled=true' --set 'ms.gen=2' --set 'ms.learn=false' --set 'ms.gen2_sim=true') ;;
  *) echo "unknown arm $ARM"; exit 2 ;;
esac
if [ "$MODE" = learn ]; then
  FEATS="user login,full-text search,file uploads,background jobs"; PASSES=${MS_PASSES:-3}
  EXTRA=("${LCL[@]}" "${ARMSET[@]}")
else
  FEATS="page caching,https access,public website,order history"; PASSES=${MS_EVAL_PASSES:-2}
  FROM=(--init-from "$INIT" --init-mode weights)
  [ "$INIT" = fresh ] && FROM=()          # pre-learning weights (CPU: the seed's initial weights)
  [ "$INIT" = life ] && FROM=(--init-from "$LIFE" --init-mode weights)   # pre-learning weights (GPU: m73.6)
  EXTRA=("${LCL[@]}" "${ARMSET[@]}" --set 'agent.learning=false' --set 'lcl.explore_rate=0.0'
         --set 'lcl.alpha_fixed=4.0' --set 'lcl.intent_fixed=1.0')
  # the strategic network at full authority only where it learned (MS); MS0 keeps its evidence model
  # (agent.learning=false stops every gradient step; ms.learn stays as trained so its conditioning is used)
  case "$ARM" in MS|MSF|MSh|MS2|MS2F|MS2s|MS2sF) EXTRA+=(--set 'ms.authority_fixed=1.0') ;; esac
  # generation 2's acquired strategic knowledge is used only through the learned policy (MS2F / MS2sF); MS2n / MS2sn
  # keep the same weights with the bootstrap's strategic decisions
fi
# further KEY=VALUE overrides of an experimental condition (e.g. MS_SETS="lcl.base_read_bias=10"), recorded in the run
for kv in ${MS_SETS:-}; do EXTRA+=(--set "$kv"); done
[ -n "${MS_EXTERNAL_WRITES:-}" ] && EXTRA+=(--external-writes)
mkdir -p "$ROOT/$SUB/w$WORLD"
NAME=${MODE}_${ARM}_s${SEED}${MS_TAG:-}
exec $PY -m cam_live.eval.servicelab run --name "$NAME" --root "$ROOT/$SUB/w$WORLD" --world "$WORLD" --seed "$SEED" \
    --family ${MS_FAMILY:-SLS} --base C --features "$FEATS" --passes $PASSES --decisions ${MS_DECISIONS:-16} --k ${MS_K:-$K} \
    --resume "${FROM[@]}" "${DEVARGS[@]}" "${EXTRA[@]}" >> "$ROOT/$SUB/w$WORLD/$NAME.log" 2>&1
