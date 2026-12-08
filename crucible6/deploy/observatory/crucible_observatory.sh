#!/bin/bash
# Crucible Superlearning Observatory: read-only report server (scripts/observatory_server.py).
# Install (the LEAD does this, not WS-OBS): copy to /opt/supervisor-scripts/, chmod +x, copy
# crucible_observatory.conf to /etc/supervisor/conf.d/, add the "Crucible Observatory" entry to /etc/portal.yaml
# (docs/OBSERVATORY.md section 4), then: supervisorctl reread && supervisorctl update && supervisorctl restart caddy.
# Binds 127.0.0.1 only; external access only through the Caddy token-auth edge.
utils=/opt/supervisor-scripts/utils
. "${utils}/logging.sh"
. "${utils}/environment.sh"
. "${utils}/exit_portal.sh" "Crucible Observatory"

C6_DIR="${OBS_C6_DIR:-/workspace/agentrs-wt-c6/crucible6}"         # a checkout of feat/crucible-6-universe
REPORTS="${OBS_REPORTS_ROOT:-/workspace/crucible6-runs/obs/reports-live}"
PORT="${OBS_PORT:-17311}"
mkdir -p "${REPORTS}"
cd "${C6_DIR}" || exit 1
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src
exec taskset -c "${OBS_CPUS:-52-53,108-109}" /workspace/venvs/crucible/bin/python -u scripts/observatory_server.py \
    --root "${REPORTS}" --host 127.0.0.1 --port "${PORT}" 2>&1
