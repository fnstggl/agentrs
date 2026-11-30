#!/bin/bash
# Operator tool: SIGN the standing live authorization for CAM's Discord deployment, without starting anything.
# RUN BY THE OPERATOR in an interactive terminal (root). It creates your Ed25519 signing key once
# (/root/.config/camlive/operator_ed25519, 0600 - it never leaves this machine), shows exactly what will be authorized
# and signs only after you TYPE THE OBJECTIVE ID (discord-100-live). The record is bound to the task file's hash, its
# limits and the time window; it grants the standing profile owned-infrastructure-1 (routine management of the task's
# own Discord server; read-only public web; the sandbox) and nothing else - no money, no new accounts or credentials,
# no permission changes; CAM cannot widen it.
#
#   bash cam_live/tools/sign_live.sh [HOURS]          (default 72)
# Output: /root/.config/camlive/discord-100-live.signed.json (the launch uses it: tools/launch_signed.sh)
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
HOURS=${1:-72}
CONF=/root/.config/camlive
PY=$REPO/.venv_ornith/bin/python
export PYTHONPATH=$REPO/cam_live/src
[ -t 0 ] || { echo "sign_live.sh: run this in an interactive terminal (the signature is your typed act)" >&2; exit 2; }
mkdir -p "$CONF" && chmod 700 "$CONF"
if [ ! -s "$CONF/operator_ed25519" ]; then
  echo "creating your operator signing key in $CONF (once)"
  $PY -m cam_live.harness.auth.opctl init-operator-key --private "$CONF/operator_ed25519" \
      --public "$CONF/operator_ed25519.pub"
fi
$PY "$REPO/cam_live/tools/authorize_live.py" --task "$REPO/cam_live/tasks/discord_100_live.yaml" \
    --private "$CONF/operator_ed25519" --hours "$HOURS" --out "$CONF/discord-100-live.signed.json" \
    --read 'https://*' --read 'http://*' --standing owned-infrastructure-1
chmod 600 "$CONF/discord-100-live.signed.json"
echo "signed: $CONF/discord-100-live.signed.json (valid $HOURS h from now)"
