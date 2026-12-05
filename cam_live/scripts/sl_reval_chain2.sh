#!/bin/bash
# LCL re-validation, second part (2026-12-03/04; asked by the live session after merging f40d8f2e5). One GPU,
# sequential; every start checkpoint checked (decision count at save) before launch; the runtime's per-objective
# checkpoints and the learner's promoted rollback copies reduced to their metadata after each run.
#   sl_reval_chain2.sh GPU STEP [STEP ...]
# Steps:
#   cur_Fw1 cur_E8w1   world 1 (different mechanics) on the corrected code: F from m73.6, E8 from the corrected
#                      learning run's final checkpoint (does the changed-mechanics adaptation stop the perseveration
#                      seen with the original code?)
#   probe8             generation probe with the original learning run's final weights (sl_reval_probe.sh)
#   e9e_EH8            frozen Ornith + own records comparison on its original code (9e4270372), trained arm EH from
#                      the original learning run's FINAL weights (obj07, decisions=107); matched with the original
#                      eval_FH / eval_AH records
#   sup_E8 sup_ES8 sup_ESG8   Superlearner's held-out arms (feat/cam-superlearner + feat/cam-live's fixed
#                      servicelab.py, branch feat/superlearner-reval) from the FINAL checkpoints of its learning runs
#                      (learn_L obj07 decisions=109, learn_S obj07 decisions=111) instead of its first-objective ones
#   cur_EH8 cur_AH cur_FH     the records comparison on the corrected code (EH from the corrected run's final weights)
set -u
GPU=$1; shift
REPO=/workspace/agentrs
HERE=$(cd "$(dirname "$0")/../.." && pwd)
E9E=${SL_E9E:-/workspace/agentrs-wt-lclreval-9e4}
SUP=${SL_SUP:-/workspace/agentrs-wt-lclreval-super}
ROOT=${SL_REVAL_ROOT:-/workspace/agentrs-lclreval-runs}
M736=$REPO/runs/cam_live/live/discord-100-planning-20261129T213850Z/checkpoints/ckpt_00000095
ORIG=$REPO/runs/cam_live/sl/main/w0/learn_L/obj07/checkpoints/ckpt_00000002
SUPL=/workspace/agentrs-cache/sl_super/w0/learn_L/obj07/checkpoints/ckpt_00000002
SUPS=/workspace/agentrs-cache/sl_super/w0/learn_S/obj07/checkpoints/ckpt_00000002
CURL=$ROOT/cur/w0/learn_L/agent_checkpoint_obj07
PY=$REPO/.venv_ornith/bin/python
LOG=$ROOT/chain_gpu$GPU.log
mkdir -p "$ROOT"
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
gate() {
  local procs free
  procs=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader | wc -l)
  free=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)
  [ "$procs" -eq 0 ] || { say "GPU $GPU busy ($procs processes): stop"; exit 3; }
  [ "$free" -ge "${SL_MIN_FREE_GB:-45}" ] || { say "/workspace ${free} GB free (< ${SL_MIN_FREE_GB:-45}): stop"; exit 4; }
}
decisions_of() { $PY -c "import json,re,sys; print(re.search(r'decisions=(\d+)', json.load(open(sys.argv[1]+'/MANIFEST.json'))['notes']).group(1))" "$1"; }
check() { local got; got=$(decisions_of "$1"); [ "$got" = "$2" ] || { say "start $1 holds decisions=$got, expected $2: refused"; exit 5; }; }
slim() { for c in "$1"/obj*/checkpoints/ckpt_* "$1"/agent_checkpoint "$1"/agent/learner/promoted/ckpt_*; do
  [ -d "$c" ] && [ ! -L "$c" ] && find "$c" -mindepth 1 -maxdepth 1 ! -name MANIFEST.json ! -name state.json -exec rm -rf {} +; done; }
env_run() {   # CODE_DIR then the servicelab run arguments
  local code=$1; shift
  CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 HF_HOME=/workspace/agentrs-cache/hf_home CAM_LIVE_HOME=$REPO/runs/cam_live \
  PYTHONHASHSEED=0 PYTHONPATH=$code/cam_live/src CAM_LIVE_EVAL_COMMIT=$(git -C "$code" rev-parse --short HEAD) \
  $PY -m cam_live.eval.servicelab run "$@"
}
mine() {   # NAME WORLD ARM INIT EXPECT (this checkout's sl_accept.sh: explicit, checked starts)
  local name=$1 world=$2 arm=$3 init=${4:-} expect=${5:-}
  say "start $name world $world (code $(git -C "$HERE" rev-parse --short HEAD), eval $arm, start ${init:-none} $expect)"
  SL_ROOT=$ROOT/cur SL_NAME=$name SL_INIT_EXPECT=$expect bash "$HERE/cam_live/scripts/sl_accept.sh" eval "$GPU" "$world" "$arm" "$init"
  local rc=$?; slim "$ROOT/cur/w$world/$name"; say "end $name world $world rc=$rc"
}
LCLEVAL=(--set 'lcl.enabled=true' --set 'agent.selection_rule="lcl"' --set 'lcl.steps_per_decision=3'
         --set 'agent.learning=false' --set 'lcl.explore_rate=0.0' --set 'lcl.alpha_fixed=4.0' --set 'lcl.intent_fixed=1.0')
W0="page caching,https access,public website,order history"
for step in "$@"; do
  gate
  case "$step" in
    cur_Fw1)  check "$M736" 88; mine eval_F 1 F "$M736" "decisions=88" ;;
    cur_E8w1) mine eval_E8 1 E "$CURL" "objectives=8" ;;
    probe8)   say "start generation probe E8"; bash "$HERE/cam_live/scripts/sl_reval_probe.sh" "$GPU" >> "$LOG" 2>&1
              say "end generation probe E8 rc=$?" ;;
    e9e_EH8)  check "$ORIG" 107; mkdir -p "$ROOT/e9e/w0"
              say "start eval_EH8 (code $(git -C "$E9E" rev-parse --short HEAD), start $ORIG decisions=107)"
              env_run "$E9E" --name eval_EH8 --root "$ROOT/e9e/w0" --world 0 --base C --features "$W0" --passes 2 \
                  --decisions 16 --resume --init-from "$ORIG" --init-mode weights "${LCLEVAL[@]}" \
                  --set 'agent.proposer_past_objectives_chars=6000' >> "$ROOT/e9e/w0/eval_EH8.log" 2>&1
              rc=$?; slim "$ROOT/e9e/w0/eval_EH8"; say "end eval_EH8 rc=$rc" ;;
    sup_E8|sup_ES8|sup_ESG8)
              arm=${step#sup_}; arm=${arm%8}; init=$SUPS; want=111; [ "$arm" = E ] && { init=$SUPL; want=109; }
              check "$init" "$want"
              say "start superlearner eval_$arm (code $(git -C "$SUP" rev-parse --short HEAD), start $init decisions=$want)"
              SL_ROOT=$ROOT/super SL_CODE=$SUP bash "$SUP/cam_live/scripts/sl_accept.sh" eval "$GPU" 0 "$arm" "$init"
              rc=$?; slim "$ROOT/super/w0/eval_$arm"; say "end superlearner eval_$arm rc=$rc" ;;
    cur_EH8)  mine eval_EH8 0 EH "$CURL" "objectives=8" ;;
    cur_AH)   mine eval_AH 0 AH ;;
    cur_FH)   check "$M736" 88; mine eval_FH 0 FH "$M736" "decisions=88" ;;
    *) say "unknown step $step"; exit 2 ;;
  esac
done
say "chain2 done: $*"
