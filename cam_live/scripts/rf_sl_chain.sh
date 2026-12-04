#!/bin/bash
# RF section 6 on ServiceLab with live Ornith (feat/cam-reward-lcl; docs/RF.md section 6). Runs the named steps in order
# on one GPU, from this checkout's code, the corrected ServiceLab evaluation (feat/lcl-sl-revalidate merged).
#   rf_sl_chain.sh GPU STEP [STEP ...]
# Learning arms start from m73.6 (ckpt_00000095, decisions=88) like sl_accept.sh learn L, 4 training features x 2 passes,
# 16 decisions each, keep the checkpoints after objectives 1 / 4 / 8. The current-LCL baseline of world 0 without decoys
# is the LCL re-validation session's cur learn_L (same corrected code with relevance off).
#   LRf      LCL + learned relevance at fixed authority 1 (what learning relevance contributes), world 0
#   ELRf     held-out (page caching, https access, public website, order history), weights only from LRf after 8
#            objectives, learning off, LCL authorities fixed as in sl_accept.sh eval, relevance fixed 1
#   Ld       current LCL in the misleading-metric condition (--decoy: a healthy decoy breaks the acceptance test)
#   LRfd     LRf in the decoy condition
#   LRd      LCL + learned relevance with authority earned by evidence (the deployable mechanism), decoy condition
#   RLRfd    retention: held-out features of world 0 WITHOUT decoys, weights only from LRfd after 8 objectives
#   RLd      the same from Ld
# Before every step: the GPU must be free of other processes and /workspace must keep 45 GB free.
set -u
GPU=$1; shift
REPO=/workspace/agentrs
HERE=$(cd "$(dirname "$0")/../.." && pwd)
ROOT=${RF_ROOT:-/workspace/agentrs-rf-runs}
LIFE=$REPO/runs/cam_live/live/discord-100-planning-20261129T213850Z/checkpoints/ckpt_00000095   # m73.6
PY=$REPO/.venv_ornith/bin/python
LOG=$ROOT/chain_gpu$GPU.log
mkdir -p "$ROOT/w0"
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }

gate() {
  local used procs free
  used=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  procs=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader | wc -l)
  free=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)
  if [ "$procs" -gt 0 ] || [ "$used" -gt 1500 ]; then say "GPU $GPU busy ($procs processes, $used MiB): stop"; exit 3; fi
  if [ "$free" -lt 45 ]; then say "/workspace has ${free} GB free (< 45): stop"; exit 4; fi
}

LCL=(--set 'lcl.enabled=true' --set 'agent.selection_rule="lcl"' --set 'lcl.steps_per_decision=3')
EVAL=(--set 'agent.learning=false' --set 'lcl.explore_rate=0.0' --set 'lcl.alpha_fixed=4.0' --set 'lcl.intent_fixed=1.0')
RELF=(--set 'lcl.relevance=true' --set 'lcl.relevance_fixed=1.0')
REL=(--set 'lcl.relevance=true')
TRAIN="user login,full-text search,file uploads,background jobs"
TEST="page caching,https access,public website,order history"

run() {   # NAME FEATURES PASSES INIT EXPECT [extra args...]
  local name=$1 feats=$2 passes=$3 init=$4 expect=$5; shift 5
  gate
  say "start $name (code $(git -C "$HERE" rev-parse --short HEAD), start $init $expect, args: $*)"
  CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 HF_HOME=/workspace/agentrs-cache/hf_home \
  CAM_LIVE_HOME=$REPO/runs/cam_live PYTHONHASHSEED=0 PYTHONPATH=$HERE/cam_live/src \
  CAM_LIVE_EVAL_COMMIT=$(git -C "$HERE" rev-parse --short HEAD) \
  $PY -m cam_live.eval.servicelab run --name "$name" --root "$ROOT/w0" --world 0 --base C \
      --features "$feats" --passes "$passes" --decisions 16 --resume \
      --init-from "$init" --init-mode weights --init-explicit --init-expect "$expect" "$@" \
      --prune-runtime-checkpoints >> "$ROOT/w0/$name.log" 2>&1
  say "end $name rc=$?"
}

for step in "$@"; do
  case "$step" in
    LRf)   run learn_LRf "$TRAIN" 2 "$LIFE" decisions=88 "${LCL[@]}" "${RELF[@]}" --keep-checkpoints 0,3,7 ;;
    ELRf)  run eval_ELRf "$TEST" 2 "$ROOT/w0/learn_LRf/agent_checkpoint_obj07" objectives=8 "${LCL[@]}" "${EVAL[@]}" "${RELF[@]}" ;;
    Ld)    run learn_Ld "$TRAIN" 2 "$LIFE" decisions=88 "${LCL[@]}" --decoy --keep-checkpoints 0,3,7 ;;
    LRfd)  run learn_LRfd "$TRAIN" 2 "$LIFE" decisions=88 "${LCL[@]}" "${RELF[@]}" --decoy --keep-checkpoints 0,3,7 ;;
    LRd)   run learn_LRd "$TRAIN" 2 "$LIFE" decisions=88 "${LCL[@]}" "${REL[@]}" --decoy --keep-checkpoints 0,3,7 ;;
    RLRfd) run eval_RLRfd "$TEST" 2 "$ROOT/w0/learn_LRfd/agent_checkpoint_obj07" objectives=8 "${LCL[@]}" "${EVAL[@]}" "${RELF[@]}" ;;
    RLd)   run eval_RLd "$TEST" 2 "$ROOT/w0/learn_Ld/agent_checkpoint_obj07" objectives=8 "${LCL[@]}" "${EVAL[@]}" ;;
    # re-runs after the held-out fix (relevance no longer refitted while learning is off; ELRf / RLRfd above refitted
    # it during evaluation), and RLRfd with relevance off at evaluation (LRfd's LCL weights alone)
    ELRfz)  run eval_ELRfz "$TEST" 2 "$ROOT/w0/learn_LRf/agent_checkpoint_obj07" objectives=8 "${LCL[@]}" "${EVAL[@]}" "${RELF[@]}" ;;
    RLRfdz) run eval_RLRfdz "$TEST" 2 "$ROOT/w0/learn_LRfd/agent_checkpoint_obj07" objectives=8 "${LCL[@]}" "${EVAL[@]}" "${RELF[@]}" ;;
    RLRfd0) run eval_RLRfd0 "$TEST" 2 "$ROOT/w0/learn_LRfd/agent_checkpoint_obj07" objectives=8 "${LCL[@]}" "${EVAL[@]}" ;;
    *) say "unknown step $step"; exit 2 ;;
  esac
done
