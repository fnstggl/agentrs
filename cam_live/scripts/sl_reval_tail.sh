#!/bin/bash
# LCL re-validation (2026-12-03), after sl_reval_chain.sh: different mechanics on the corrected code (world 1: F from
# m73.6, E8 from the corrected learning run's final checkpoint), then the generation probe with the original learning
# run's real final weights (sl_reval_probe.sh). One GPU, sequential, each start checkpoint checked.
#   sl_reval_tail.sh GPU
set -u
GPU=$1
HERE=$(cd "$(dirname "$0")/../.." && pwd)
ROOT=${SL_REVAL_ROOT:-/workspace/agentrs-lclreval-runs}
M736=/workspace/agentrs/runs/cam_live/live/discord-100-planning-20261129T213850Z/checkpoints/ckpt_00000095
LOG=$ROOT/chain_gpu$GPU.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
gate() {
  local procs free
  procs=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader | wc -l)
  free=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)
  [ "$procs" -eq 0 ] || { say "GPU $GPU busy: stop"; exit 3; }
  [ "$free" -ge "${SL_MIN_FREE_GB:-45}" ] || { say "/workspace ${free} GB free (< ${SL_MIN_FREE_GB:-45}): stop"; exit 4; }
}
slim_promoted() { for c in "$1"/agent/learner/promoted/ckpt_*; do
  [ -d "$c" ] && find "$c" -mindepth 1 -maxdepth 1 ! -name MANIFEST.json ! -name state.json -exec rm -rf {} +; done; }
gate; say "start eval_F world 1 (corrected code)"
SL_ROOT=$ROOT/cur SL_NAME=eval_F SL_INIT_EXPECT=decisions=88 bash "$HERE/cam_live/scripts/sl_accept.sh" eval "$GPU" 1 F "$M736"
say "end eval_F world 1 rc=$?"; slim_promoted "$ROOT/cur/w1/eval_F"
gate; say "start eval_E8 world 1 (corrected code)"
SL_ROOT=$ROOT/cur SL_NAME=eval_E8 SL_INIT_EXPECT=objectives=8 bash "$HERE/cam_live/scripts/sl_accept.sh" eval "$GPU" 1 E \
    "$ROOT/cur/w0/learn_L/agent_checkpoint_obj07"
say "end eval_E8 world 1 rc=$?"; slim_promoted "$ROOT/cur/w1/eval_E8"
gate; say "start generation probe E8 (original code, original learning run's final weights)"
bash "$HERE/cam_live/scripts/sl_reval_probe.sh" "$GPU" >> "$LOG" 2>&1
say "tail done"
