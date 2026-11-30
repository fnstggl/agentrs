#!/bin/bash
# Operator tool: start CAM Live's sustained autonomous Discord deployment (directive 2026-11-30 §9-§12).
# RUN BY THE OPERATOR, in an interactive terminal, as root. It
#   1. creates the operator's signing key once (/root/.config/camlive/operator_ed25519, 0600; never leaves this machine),
#   2. calls tools/launch_live.sh, which stores the Discord credential (/root/.config/camlive/discord_bot_token, 0600)
#      in the run's vault, shows what will be authorized, asks you to TYPE THE OBJECTIVE ID (discord-100-live) and
#      only then signs the standing authorization record - signing is the operator's act, never an agent's,
#   3. starts the run: CAM continues its lifetime (weights, optimizer states, calibration, retention replay) from
#      the newest lifetime state and acts with zero routine intervention inside what the record authorizes.
#
#   bash cam_live/tools/deploy_live.sh [HOURS] [INIT_FROM]
#     HOURS      authorization window (default 72); the task's adaptive budgets extend while the run progresses
#     INIT_FROM  lifetime source (default: the restored live attempt 7, model m73.6)
# After it starts: status   PYTHONPATH=cam_live/src .venv_ornith/bin/python -m cam_live.runtime.cli status
#                  report   ... -m cam_live.runtime.cli plan-report --run-dir <run>   (CAM's own notes / requests)
#                  stop     ... -m cam_live.runtime.cli stop --run-dir <run>
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
HOURS=${1:-72}
INIT=${2:-$REPO/runs/cam_live/live/discord-100-planning-20261129T213850Z}
CONF=/root/.config/camlive
PY=$REPO/.venv_ornith/bin/python
export PYTHONPATH=$REPO/cam_live/src HF_HUB_OFFLINE=1 HF_HOME=${HF_HOME:-/workspace/agentrs-cache/hf_home}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
[ -t 0 ] || { echo "deploy_live.sh: run this in an interactive terminal (the signature is your typed act)" >&2; exit 2; }
[ -s "$CONF/discord_bot_token" ] || { echo "deploy_live.sh: $CONF/discord_bot_token (0600) is missing" >&2; exit 2; }
# the GPU lease's lock file (runtime.gpu_lock: auto; config.GPU_LOCK_PATH): on this machine CAM's process owns its GPU
# (CUDA_VISIBLE_DEVICES), so the lock only orders CAM's own processes; readable / lockable by the learner's service uid
[ -e "$REPO/runs/gpu_heavy.lock" ] || install -m 0666 /dev/null "$REPO/runs/gpu_heavy.lock"
if [ ! -s "$CONF/operator_ed25519" ]; then
  echo "creating your operator signing key in $CONF (once)"
  $PY -m cam_live.harness.auth.opctl init-operator-key --private "$CONF/operator_ed25519" \
      --public "$CONF/operator_ed25519.pub"
fi
export CAM_LIVE_RUN_DIR=${CAM_LIVE_RUN_DIR:-$REPO/runs/cam_live/live/discord-100-live-$(date -u +%Y%m%dT%H%M%SZ)}
bash "$REPO/cam_live/tools/launch_live.sh" --accept-ephemeral-storage \
     --config "$REPO/cam_live/configs/cam_live_lcl.yaml" --init-from "$INIT" --init-mode lifetime \
     "$REPO/cam_live/tasks/discord_100_live.yaml" "$HOURS" \
     --read 'https://*' --read 'http://*' --standing owned-infrastructure-1
# off-box learning-state backups every 2 h while the run lives (GitHub Release assets; tools/backup_loop.sh)
if [ -f "$CAM_LIVE_RUN_DIR/state.json" ]; then
  nohup bash "$REPO/cam_live/tools/backup_loop.sh" "$CAM_LIVE_RUN_DIR" 7200 3 >> "$CAM_LIVE_RUN_DIR.backup.log" 2>&1 &
  echo "backups: every 2 h to GitHub Releases ckpt-camlive-live-$(basename "$CAM_LIVE_RUN_DIR")-* (log $CAM_LIVE_RUN_DIR.backup.log)"
fi
