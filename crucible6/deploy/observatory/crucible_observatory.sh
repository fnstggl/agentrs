#!/bin/bash
# Crucible Superlearning Observatory (WS-OBS, recovery round R1): the read-only, token-authenticated report server and
# the milestone watcher that regenerates the live report from real run records (scripts/observatory_service.py).
# Docs: crucible6/docs/OBSERVATORY.md section 4.
#
# Install (supervisor program `crucible_observatory`; touches no other program, Caddy or /etc/portal.yaml):
#   install -m 0755 deploy/observatory/crucible_observatory.sh /opt/supervisor-scripts/crucible_observatory.sh
#   install -m 0644 deploy/observatory/crucible_observatory.conf /etc/supervisor/conf.d/crucible_observatory.conf
#   supervisorctl reread && supervisorctl add crucible_observatory      # never `supervisorctl update`
#
# * Binds 127.0.0.1 only. Every external port of the instance is taken, and the service is deliberately NOT in
#   /etc/portal.yaml, so this wrapper does not source exit_portal.sh (it would self-skip). Remote access is an SSH
#   local forward; every path except /healthz needs the token in ${OBS_STATE_DIR}/token (0600, created on first start).
# * Pinned to the WS-OBS lane (logical CPUs 104-105); report generation runs at nice 10; no GPU.
# * Reads run records and registries read-only; writes only the reports root, the snapshot file and the state dir,
#   all under ${OBS_HOME} (the service refuses to start if they overlap a read root).
utils=/opt/supervisor-scripts/utils
. "${utils}/logging.sh"
. "${utils}/environment.sh"

C6_DIR="${OBS_C6_DIR:-/workspace/agentrs-wt-c6-obs-deploy/crucible6}"   # checkout the service runs from
OBS_HOME="${OBS_HOME:-/workspace/crucible6-runs/obs}"
REPORTS="${OBS_REPORTS_ROOT:-${OBS_HOME}/reports-live}"
STATE="${OBS_STATE_DIR:-${OBS_HOME}/state}"
SNAPSHOT="${OBS_SNAPSHOT:-${OBS_HOME}/snapshot/latest.html}"
PORT="${OBS_PORT:-17311}"
# colon-separated [kind=]path roots; the kind labels the root, the evidence class comes from the records
R=/workspace/crucible6-runs
TELEMETRY_ROOTS="${OBS_TELEMETRY_ROOTS:-phase2=${R}/exp:persist=${R}/persist:continual=${R}/cl:skills=${R}/sk/records}"
REGISTRY_ROOTS="${OBS_REGISTRY_ROOTS:-phase2=${R}/exp:persist=${R}/persist:continual=${R}/cl:dx=${R}/dx/registry}"
REPLAYS="${OBS_REPLAYS_DIR:-${OBS_HOME}/replays}"
# Observatory-owned evaluator-side replay records of the Phase 2 pilot's frozen checkpoints, regenerated (only what is
# missing) before each report; set OBS_PHASE2_REPLAYS= (empty) to turn it off
PHASE2_REPLAYS="${OBS_PHASE2_REPLAYS-${REPLAYS}/phase2}"

args=()
IFS=: read -r -a _t <<< "${TELEMETRY_ROOTS}"
for r in "${_t[@]}"; do [ -n "$r" ] && args+=(--telemetry-root "$r"); done
IFS=: read -r -a _g <<< "${REGISTRY_ROOTS}"
for r in "${_g[@]}"; do [ -n "$r" ] && args+=(--registry-root "$r"); done
[ -d "${REPLAYS}" ] && args+=(--replays "${REPLAYS}")
[ -n "${PHASE2_REPLAYS}" ] && args+=(--phase2-replays-out "${PHASE2_REPLAYS}" \
    --phase2-runs-root "${OBS_PHASE2_RUNS_ROOT:-${R}/exp/phase2}")

mkdir -p "${REPORTS}" "$(dirname "${SNAPSHOT}")"
cd "${C6_DIR}" || { echo "crucible_observatory: ${C6_DIR} missing"; exit 1; }
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    MKL_DYNAMIC=FALSE PYTHONPATH=src MPLCONFIGDIR="${STATE}/mpl"
exec taskset -c "${OBS_CPUS:-104-105}" /workspace/venvs/crucible/bin/python -u scripts/observatory_service.py \
    --root "${REPORTS}" --host 127.0.0.1 --port "${PORT}" --state-dir "${STATE}" \
    --token-file "${STATE}/token" --create-token --snapshot-path "${SNAPSHOT}" \
    --poll "${OBS_WATCH_SECONDS:-60}" --min-interval "${OBS_MIN_INTERVAL:-120}" "${args[@]}" 2>&1
