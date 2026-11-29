#!/bin/bash
# Operator tool: start a live CAM Live task (separated services). RUN BY THE OPERATOR, not by an agent:
# step 3 asks the operator to type the objective id before the authorization record is signed — signing is the
# operator's explicit act and is never done on the operator's behalf.
#
#   bash cam_live/tools/launch_live.sh [--accept-ephemeral-storage] cam_live/tasks/discord_100_planning.yaml 8 \
#        --read 'https://*' --read 'http://*'
#
# arguments: [--accept-ephemeral-storage] [--init-from PATH --init-mode lifetime|weights] [--config FILE]
#            [--preflight-only] TASK_FILE HOURS [authorize_live.py options: --read / --owned / --preauthorize /
#            --account / --note]
#   --accept-ephemeral-storage  the operator accepts that this machine has no persistent volume (the doctor's
#           persistent_storage check would otherwise block live mode); recorded in run.json / preflight.json and
#           shown in status. Run data is then lost with the machine: copy `cam-live plan-report --out F` off the box.
#   --init-from PATH --init-mode MODE  (LL) start from previously acquired intelligence instead of fresh weights:
#           PATH a checkpoint or an earlier run directory (its newest checkpoint), copied into <run>/init; MODE
#           lifetime (weights, optimizer states, learned calibration, retention replay; this run's own ledger and
#           records) or weights (neural weights only). Passed to `cam-live run`; recorded in run.json.
#   --config FILE  the configuration file instead of configs/cam_live.yaml (CAM on Ornith-1.5-9B, the default since
#           2026-11-29d; e.g. configs/qwen3_4b.yaml: the Qwen3-4B default before it); passed to `cam-live run`,
#           recorded in run.json.
#   --preflight-only  a dry run: `cam-live run --preflight-only` (readiness report, and the warm start's signature
#           check when --init-from is given). Nothing is stored, signed, copied or started; HOURS may be left out and
#           no terminal is needed.
#   HOURS   length of the authorization window (the task's own limits still bound the run)
# environment: CAM_LIVE_RUN_DIR (default runs/cam_live/live/<objective>-<UTC time>), CAM_LIVE_OPERATOR_KEY
#   (default /root/.config/camlive/operator_ed25519), CAM_LIVE_CONF (default /root/.config/camlive),
#   CAM_LIVE_PYTHON (default: the interpreter the configuration's backbone needs, `python -m cam_live.runtime.defaults
#   --config FILE`: <repo>/.venv_ornith/bin/python for Ornith-1.5-9B (flash-linear-attention; the default
#   configuration), <repo>/.venv/bin/python otherwise - the supervisor starts every service with the interpreter it
#   runs under; the doctor's backbone_kernels check, in the preflight, refuses one without the kernels)
#
# What it does:
#   1. stores the Discord bot credential in the run's vault and the verifier's own copy (cam_live.harness.credentials,
#      read from the operator's 0600 file; nothing is printed);
#   2. places the operator's public key where the authorization service looks (<run>/auth/keys/operator.pub);
#   3. shows what will be authorized and signs the live record after the operator types the objective id
#      (tools/authorize_live.py; the private key never leaves that tool);
#   4. `cam-live run`: the supervisor starts the services, registers the task and the record, runs the preflight
#      against the running services (read-only Discord identity / permission check) and starts the learner only if
#      every live item is confirmed. Otherwise nothing is started and the missing items are printed.
# Afterwards: `cam-live status --run-dir R`, `cam-live dashboard --run-dir R`, `cam-live stop --run-dir R`,
#   `python -m cam_live.harness.operator_requests --run-dir R list`.
set -euo pipefail
RUNOPT=()
CFGOPT=()
PREFLIGHT_ONLY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --accept-ephemeral-storage) RUNOPT+=(--accept-ephemeral-storage); shift ;;
    --init-from|--init-mode) [ $# -ge 2 ] || { echo "launch_live.sh: $1 needs a value" >&2; exit 2; }
                             RUNOPT+=("$1" "$2"); shift 2 ;;
    --config) [ $# -ge 2 ] || { echo "launch_live.sh: $1 needs a value" >&2; exit 2; }
              CFGOPT=(--config "$(readlink -f "$2")"); RUNOPT+=("${CFGOPT[@]}"); shift 2 ;;
    --preflight-only) PREFLIGHT_ONLY=1; shift ;;
    *) break ;;
  esac
done
CONF=${CAM_LIVE_CONF:-/root/.config/camlive}
KEY=${CAM_LIVE_OPERATOR_KEY:-$CONF/operator_ed25519}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
export PYTHONPATH=$REPO/cam_live/src
# the stack's interpreter (OD, 2026-11-29d): CAM_LIVE_PYTHON, else the one the configuration's backbone needs (any
# interpreter with PyYAML can read the configuration; .venv_ornith if .venv is absent)
if [ -n "${CAM_LIVE_PYTHON:-}" ]; then
  PY=$CAM_LIVE_PYTHON
else
  BOOT=$REPO/.venv/bin/python; [ -x "$BOOT" ] || BOOT=$REPO/.venv_ornith/bin/python
  PY=$("$BOOT" -m cam_live.runtime.defaults "${CFGOPT[@]}")
fi
command -v "$PY" >/dev/null || { echo "launch_live.sh: interpreter $PY not found (set CAM_LIVE_PYTHON)" >&2; exit 4; }
echo "interpreter: $PY" >&2
if [ "$PREFLIGHT_ONLY" = 1 ]; then
  [ $# -ge 1 ] || { sed -n '2,32p' "$0"; exit 2; }
  exec $PY -m cam_live.runtime.cli run --preflight-only --task "$(readlink -f "$1")" "${RUNOPT[@]}"
fi
[ $# -ge 2 ] || { sed -n '2,32p' "$0"; exit 2; }
TASK=$(readlink -f "$1"); HOURS=$2; shift 2
[ -t 0 ] || { echo "launch_live.sh: run this in an interactive terminal (the signature needs the operator's typed confirmation)" >&2; exit 2; }
OBJ=$($PY -c "import sys; from cam_live.runtime.tasks import load_task; print(load_task(sys.argv[1], for_run=True).objective_id)" "$TASK")
R=${CAM_LIVE_RUN_DIR:-$REPO/runs/cam_live/live/$OBJ-$(date -u +%Y%m%dT%H%M%SZ)}
[ ! -e "$R/state.json" ] || { echo "launch_live.sh: $R already holds a run" >&2; exit 3; }
mkdir -p "$R"
echo "run directory: $R"
$PY -m cam_live.harness.credentials set discord_bot_token --run-dir "$R" --from-file "$CONF/discord_bot_token"
mkdir -p "$R/auth/keys"
install -m 0644 "$CONF/operator_ed25519.pub" "$R/auth/keys/operator.pub"
$PY "$REPO/cam_live/tools/authorize_live.py" --task "$TASK" --private "$KEY" --hours "$HOURS" \
    --out "$R.signed.json" "$@"
# the browser service runs under $PY and finds Chromium in its prefix's share/cam_live/ms-playwright (it cannot reach
# the operator's own Playwright download): make sure that shared copy exists for this interpreter (idempotent; live
# attempt 5's .venv_ornith had none). The preflight's doctor checks it as the browser uid.
$PY -m cam_live.harness.browser --install-shared >/dev/null
$PY -m cam_live.runtime.cli run --task "$TASK" --authorization "$R.signed.json" --run-dir "$R" "${RUNOPT[@]}"
echo
echo "follow: tail -f $R/logs/supervisor.log ; $PY -m cam_live.runtime.cli status --run-dir $R"
