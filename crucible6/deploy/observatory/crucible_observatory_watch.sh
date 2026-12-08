#!/bin/bash
# Crucible Observatory: regenerates the live report when a milestone appears (visualization/watch.py): a run record
# gains a run_start / evaluation / discovery_ref / skill_stats / failure / run_end line, or a WS-DX registry store
# changes; polled every OBS_WATCH_SECONDS. Reads /workspace/crucible6-runs read-only (tails run_record*.jsonl from the
# last offset); writes only under OBS_REPORTS_ROOT. Install like crucible_observatory.sh (the LEAD does this). Not
# portal-exposed: no web port.
utils=/opt/supervisor-scripts/utils
. "${utils}/logging.sh"
. "${utils}/environment.sh"

C6_DIR="${OBS_C6_DIR:-/workspace/agentrs-wt-c6/crucible6}"
REPORTS="${OBS_REPORTS_ROOT:-/workspace/crucible6-runs/obs/reports-live}"
TELEMETRY="${OBS_TELEMETRY_ROOT:-/workspace/crucible6-runs}"
REGISTRY="${OBS_REGISTRY_ROOT:-/workspace/crucible6-runs/dx/registry}"   # the production registry only
REPLAYS="${OBS_REPLAYS_DIR:-/workspace/crucible6-runs/obs/replays}"
mkdir -p "${REPORTS}"
cd "${C6_DIR}" || exit 1
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src
exec taskset -c "${OBS_CPUS:-108-111}" nice -n 10 /workspace/venvs/crucible/bin/python -u \
    scripts/observatory_report.py --out "${REPORTS}" --telemetry-root "${TELEMETRY}" --registry-root "${REGISTRY}" \
    --replays "${REPLAYS}" --snapshot --watch "${OBS_WATCH_SECONDS:-60}" 2>&1
