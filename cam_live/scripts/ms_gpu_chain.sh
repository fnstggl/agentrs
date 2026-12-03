#!/bin/bash
# Focused validation with the actual CAM Live architecture (live Ornith-1.5-9B, CAM's lifetime weights m73.6, the real
# runtime) on ServiceLab-Strategic world 0, one GPU, steps in sequence:
#   ms_gpu_chain.sh GPU STEP...     STEP = smoke | learn:ARM | eval:ARM (from learn:ARM's final checkpoint) |
#                                   eval:MSF (the strategic mechanism with the pre-learning weights m73.6)
# ARM includes MS0 (strategic level, strategic learning off). Environment: MS_WT (worktree, default the multiscale one),
# MS_TAG / MS_SETS / MS_EXTERNAL_WRITES (a condition, passed through to ms_accept.sh). After each learning step the
# runtime's superseded promoted checkpoints (agent/learner/promoted/ckpt_*, ~340 MB each) are pruned; the final
# per-objective agent checkpoint (agent_checkpoint -> agent_checkpoint_objNN) and LATEST / PROMOTED are kept.
set -u
GPU=$1; shift
WT=${MS_WT:-/workspace/agentrs-wt-multiscale}
export MS_WT=$WT
S=$WT/cam_live/scripts/ms_accept.sh
R=$WT/runs/cam_live/ms/gpu/w0
mkdir -p $R
export MS_PASSES=${MS_PASSES:-2} MS_EVAL_PASSES=${MS_EVAL_PASSES:-2}
log() { echo "$(date -u +%FT%TZ) $*" >> $R/chain.log; }
prune() {   # keep the promoted checkpoints LATEST and PROMOTED name; drop the rest
  local P=$R/$1/agent/learner/promoted keep d
  [ -d "$P" ] || return 0
  keep=" $(cat $P/LATEST $P/PROMOTED 2>/dev/null | tr '\n' ' ') "
  for d in $P/ckpt_*; do
    [ -d "$d" ] || continue
    case "$keep" in *" $(basename $d) "*) ;; *) rm -rf "$d" ;; esac
  done
  log "pruned $1: $(du -sh $R/$1 2>/dev/null | cut -f1)"
}
log "chain on GPU $GPU [${MS_TAG:-} sets=${MS_SETS:-} xw=${MS_EXTERNAL_WRITES:-}] ($(git -C $WT rev-parse --short HEAD)): $*"
for step in "$@"; do
  case "$step" in
    smoke) MS_PASSES=1 MS_DECISIONS=4 MS_TAG=_smoke bash $S learn $GPU 0 MS 0 ;;
    learn:*) bash $S learn $GPU 0 ${step#learn:} 0; rc=$?; prune learn_${step#learn:}_s0${MS_TAG:-}; (exit $rc) ;;
    eval:MSF) bash $S eval $GPU 0 MSF life 0 ;;
    eval:MSn) bash $S eval $GPU 0 MSn $R/learn_MS_s0/agent_checkpoint 0 ;;
    wait:*) until grep -q "${step#wait:} rc=" $R/chain.log; do sleep 60; done ;;
    eval:*) A=${step#eval:}; bash $S eval $GPU 0 $A $R/learn_${A}_s0/agent_checkpoint 0 ;;
  esac
  log "$step rc=$?"
done
log "chain done"
