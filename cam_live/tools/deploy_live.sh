#!/bin/bash
# Operator tool: start CAM Live's sustained autonomous Discord deployment (directive 2026-11-30 §9-§12).
# RUN BY THE OPERATOR, in an interactive terminal, as root. One command:
#   1. signs the standing live authorization (tools/sign_live.sh: your signing key is created once; you TYPE THE
#      OBJECTIVE ID discord-100-live before anything is signed - signing is the operator's act, never an agent's);
#   2. waits until the deployment GPU has no other process (the acceptance experiments may still hold it);
#   3. starts the run: the Discord credential (/root/.config/camlive/discord_bot_token, 0600) goes into the run's
#      vault and the verifier's own copy, the supervisor starts the separated services, registers the task and the
#      signed record, runs the preflight against them and starts the learner only if every live item is confirmed.
#      CAM continues its lifetime (weights, optimizer states, calibration, retention replay) from m73.6 with LCL
#      (configs/cam_live_lcl.yaml) and acts with zero routine intervention inside what the record authorizes;
#   4. starts off-box learning-state backups every 2 h (GitHub Release assets, tools/backup_loop.sh).
#
#   bash cam_live/tools/deploy_live.sh [HOURS=72] [GPU=0 | "0,1"] [INIT_FROM]
# Afterwards: status  PYTHONPATH=cam_live/src .venv_ornith/bin/python -m cam_live.runtime.cli status --run-dir <run>
#             CAM's own report  ... -m cam_live.runtime.cli plan-report --run-dir <run>
#             CAM's resource requests  ... -m cam_live.harness.operator_requests --run-dir <run> list
#             stop  ... -m cam_live.runtime.cli stop --run-dir <run>
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
HOURS=${1:-72}
GPU=${2:-0}
INIT=${3:-$REPO/runs/cam_live/live/discord-100-planning-20261129T213850Z}
CONF=/root/.config/camlive
PY=$REPO/.venv_ornith/bin/python
TASK=$REPO/cam_live/tasks/discord_100_live.yaml
CFG=$REPO/cam_live/configs/cam_live_lcl.yaml
case "$GPU" in *,*) CFG=$REPO/cam_live/configs/cam_live_lcl_2gpu.yaml ;; esac   # "0,1": the backbone on two GPUs
SIGNED=$CONF/discord-100-live.signed.json
export PYTHONPATH=$REPO/cam_live/src HF_HUB_OFFLINE=1 HF_HOME=${HF_HOME:-/workspace/agentrs-cache/hf_home}
[ -s "$CONF/discord_bot_token" ] || { echo "deploy_live.sh: $CONF/discord_bot_token (0600) is missing" >&2; exit 2; }
# 1. the operator's signature
bash "$REPO/cam_live/tools/sign_live.sh" "$HOURS"
# 2. the GPU
echo "waiting for GPU $GPU to be free (acceptance experiments may still run there) ..."
while nvidia-smi --query-compute-apps=pid --format=csv,noheader --id="$GPU" 2>/dev/null | grep -q '[0-9]'; do sleep 30; done
export CUDA_VISIBLE_DEVICES=$GPU
# 3. the run (what tools/launch_live.sh does after its signing step)
R=${CAM_LIVE_RUN_DIR:-$REPO/runs/cam_live/live/discord-100-live-$(date -u +%Y%m%dT%H%M%SZ)}
[ ! -e "$R/state.json" ] || { echo "deploy_live.sh: $R already holds a run" >&2; exit 3; }
# the separated services' system users (no login, no home; idempotent) - live mode refuses to start without them
$PY -c "from cam_live.harness import ensure_service_users; ensure_service_users()"
mkdir -p "$R"
echo "run directory: $R"
[ -e "$REPO/runs/gpu_heavy.lock" ] || install -m 0666 /dev/null "$REPO/runs/gpu_heavy.lock"
# the credential first: credentials.store treats a run directory that already has auth/ as prepared by the supervisor
# (and then expects its verifier/ directory to exist)
$PY -m cam_live.harness.credentials set discord_bot_token --run-dir "$R" --from-file "$CONF/discord_bot_token"
# CAM's own inbox (operator directive 2026-12-01): the inbox-scoped AgentMail key, bound to the AgentMail API and to the
# email.* operations; released only to a granted e-mail action, never to CAM's context
if [ -s "$CONF/agentmail_api_key" ]; then
  $PY -m cam_live.harness.credentials set agentmail_api_key --run-dir "$R" --from-file "$CONF/agentmail_api_key" \
      --dest 'https://api.agentmail.to/*' --op 'email.*'
fi
mkdir -p "$R/auth/keys"
install -m 0644 "$CONF/operator_ed25519.pub" "$R/auth/keys/operator.pub"
cp "$SIGNED" "$R.signed.json"
$PY -m cam_live.harness.browser --install-shared >/dev/null
# the run's processes inherit the CPUs reserved for the live run (supervisor program camlive_cpuguard), if installed
RES=$(python3 /opt/supervisor-scripts/camlive_cpuguard.py --print-reserved 2>/dev/null || true)
${RES:+taskset -c "$RES"} $PY -m cam_live.runtime.cli run --task "$TASK" --authorization "$R.signed.json" --run-dir "$R" --config "$CFG" \
    --init-from "$INIT" --init-mode lifetime --accept-ephemeral-storage
# 4. the current live run for the supervisor services (2026-12-03, after a container stop killed run 10 and its loose
#    backup loop): camlive_keeper resumes this run after a container restart (only while its status is running);
#    camlive_backup backs it up every 2 h to GitHub Releases and does its final backup when it ends. Without those
#    services (another machine), the loop is started here as before.
echo "$R" > "$CONF/current_run"; chmod 600 "$CONF/current_run"
if supervisorctl status camlive_backup 2>/dev/null | grep -q RUNNING; then
  echo "backups: camlive_backup (supervisor) every 2 h to GitHub Releases ckpt-camlive-live-$(basename "$R")-* (log $R.backup.log)"
else
  nohup bash "$REPO/cam_live/tools/backup_loop.sh" "$R" 7200 3 >> "$R.backup.log" 2>&1 &
  echo "backups: every 2 h to GitHub Releases ckpt-camlive-live-$(basename "$R")-* (log $R.backup.log)"
fi
echo "follow: tail -f $R/logs/supervisor.log ; $PY -m cam_live.runtime.cli status --run-dir $R"
