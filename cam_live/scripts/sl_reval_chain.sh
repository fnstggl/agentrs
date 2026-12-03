#!/bin/bash
# LCL re-validation on ServiceLab (2026-12-03; docs/LCL.md "Re-validation"). Runs the named steps in order on one GPU.
#   sl_reval_chain.sh GPU STEP [STEP ...]
#
# Steps "e66_*": the code of the original held-out runs (e66b87cbd; world 1's ec90e2709 has the same cam_live/src),
#   checked out detached at $OLD, with exactly sl_accept.sh's eval arguments of that commit - so the new arms are
#   matched with the original records eval_E (start: learn_L's defective agent_checkpoint = its weights after
#   objective 1) and eval_F (m73.6). The start checkpoints are the original learning run's own runtime checkpoints
#   (byte-identical to agent.save after the same objective: obj00's equals agent_checkpoint), each checked by the
#   agent's decision count at save before launch. That code has the old verifier: matched, as the originals.
#     e66_E1rep  determinism check: eval_E's first objective again from the same weights (1 objective)
#     e66_E8     learn_L after all 8 objectives (obj07, decisions=107)     e66_E4  after 4 (obj03, decisions=57)
#     e66_E8w1   world 1 (other mechanics; 4 objectives), learn_L final
# Steps "cur_*": this checkout (corrected verifier, explicit checked starts, kept checkpoints) via sl_accept.sh.
#     cur_L cur_NL (learning arms, 8 objectives from m73.6)  cur_F (m73.6)  cur_E1 cur_E4 cur_E8 (cur_L after 1 / 4 / 8)
#     cur_A (frozen Ornith acting directly)
# Before every step: the GPU must be free of other processes and /workspace must keep SL_MIN_FREE_GB (default 45) free.
# After each step the runtime's per-objective checkpoints (e66) and the learner's promoted rollback copies (all; in a
# held-out arm they duplicate the unchanged start weights) are reduced to their metadata.
set -u
GPU=$1; shift
REPO=/workspace/agentrs
HERE=$(cd "$(dirname "$0")/../.." && pwd)
OLD=${SL_OLD:-/workspace/agentrs-wt-lclreval-e66}
ROOT=${SL_REVAL_ROOT:-/workspace/agentrs-lclreval-runs}
SRC=$REPO/runs/cam_live/sl/main/w0/learn_L
M736=$REPO/runs/cam_live/live/discord-100-planning-20261129T213850Z/checkpoints/ckpt_00000095
PY=$REPO/.venv_ornith/bin/python
LOG=$ROOT/chain_gpu$GPU.log
mkdir -p "$ROOT"
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }

gate() {
  local used procs free
  used=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  procs=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader | wc -l)
  free=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)
  if [ "$procs" -gt 0 ] || [ "$used" -gt 1500 ]; then say "GPU $GPU busy ($procs processes, $used MiB): stop"; exit 3; fi
  if [ "$free" -lt "${SL_MIN_FREE_GB:-45}" ]; then say "/workspace has ${free} GB free (< ${SL_MIN_FREE_GB:-45}): stop"; exit 4; fi
}

decisions_of() { $PY -c "import json,re,sys; m=json.load(open(sys.argv[1]+'/MANIFEST.json')); print(re.search(r'decisions=(\d+)', m.get('notes','')).group(1))" "$1"; }

slim() {   # keep the runtime checkpoints' MANIFEST.json (provenance), drop their payload
  local run=$1
  for c in "$run"/obj*/checkpoints/ckpt_* "$run"/agent_checkpoint "$run"/agent/learner/promoted/ckpt_*; do
    [ -d "$c" ] || continue
    find "$c" -mindepth 1 -maxdepth 1 ! -name MANIFEST.json -exec rm -rf {} +
  done
}

old_eval() {   # NAME WORLD INIT EXPECTED_DECISIONS FEATURES PASSES
  local name=$1 world=$2 init=$3 want=$4 feats=$5 passes=$6 got
  got=$(decisions_of "$init")
  if [ "$got" != "$want" ]; then say "$name: start $init holds decisions=$got, expected $want: refused"; exit 5; fi
  mkdir -p "$ROOT/e66/w$world"
  say "start $name (code $(git -C "$OLD" rev-parse --short HEAD), world $world, start $init decisions=$got)"
  CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 HF_HOME=/workspace/agentrs-cache/hf_home \
  CAM_LIVE_HOME=$REPO/runs/cam_live PYTHONHASHSEED=0 PYTHONPATH=$OLD/cam_live/src \
  CAM_LIVE_EVAL_COMMIT=$(git -C "$OLD" rev-parse --short HEAD) \
  $PY -m cam_live.eval.servicelab run --name "$name" --root "$ROOT/e66/w$world" --world "$world" --base C \
      --features "$feats" --passes "$passes" --decisions 16 --resume --init-from "$init" --init-mode weights \
      --set 'lcl.enabled=true' --set 'agent.selection_rule="lcl"' --set 'lcl.steps_per_decision=3' \
      --set 'agent.learning=false' --set 'lcl.explore_rate=0.0' --set 'lcl.alpha_fixed=4.0' --set 'lcl.intent_fixed=1.0' \
      >> "$ROOT/e66/w$world/$name.log" 2>&1
  local rc=$?
  slim "$ROOT/e66/w$world/$name"
  say "end $name rc=$rc"
}

cur() {   # MODE ARM NAME INIT EXPECT
  local mode=$1 arm=$2 name=$3 init=${4:-} expect=${5:-}
  say "start $name (code $(git -C "$HERE" rev-parse --short HEAD), $mode $arm, start ${init:-default} ${expect})"
  SL_ROOT=$ROOT/cur SL_NAME=$name SL_INIT_EXPECT=$expect bash "$HERE/cam_live/scripts/sl_accept.sh" "$mode" "$GPU" 0 "$arm" "$init"
  local rc=$?
  for c in "$ROOT/cur/w0/$name"/agent/learner/promoted/ckpt_*; do
    [ -d "$c" ] && find "$c" -mindepth 1 -maxdepth 1 ! -name MANIFEST.json ! -name state.json -exec rm -rf {} +
  done
  say "end $name rc=$rc"
}

W0="page caching,https access,public website,order history"
W1="user login,full-text search,file uploads,background jobs"
L=$ROOT/cur/w0/learn_L
for step in "$@"; do
  gate
  case "$step" in
    e66_E1rep) old_eval eval_E1rep 0 "$SRC/obj00/checkpoints/ckpt_00000002" 13 "page caching" 1 ;;
    e66_E8)    old_eval eval_E8 0 "$SRC/obj07/checkpoints/ckpt_00000002" 107 "$W0" 2 ;;
    e66_E4)    old_eval eval_E4 0 "$SRC/obj03/checkpoints/ckpt_00000002" 57 "$W0" 2 ;;
    e66_E8w1)  old_eval eval_E8 1 "$SRC/obj07/checkpoints/ckpt_00000002" 107 "$W1" 1 ;;
    cur_L)     cur learn L learn_L ;;
    cur_NL)    cur learn NL learn_NL ;;
    cur_F)     cur eval F eval_F "$M736" "decisions=88" ;;
    cur_E1)    cur eval E eval_E1 "$L/agent_checkpoint_obj00" "objectives=1" ;;
    cur_E4)    cur eval E eval_E4 "$L/agent_checkpoint_obj03" "objectives=4" ;;
    cur_E8)    cur eval E eval_E8 "$L/agent_checkpoint_obj07" "objectives=8" ;;
    cur_A)     cur eval A eval_A ;;
    *) say "unknown step $step"; exit 2 ;;
  esac
done
say "chain done: $*"
