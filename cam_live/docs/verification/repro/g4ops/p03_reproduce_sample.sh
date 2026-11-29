#!/bin/bash
# G4-ops probe p03: execute a sample of docs/REPRODUCE.md commands (sections 3-5, 7, 9.2, 10-12, 15) on a git-archive
# copy of 2f55078, CPU only, scratch state root. usage: bash p03_reproduce_sample.sh <copy parent dir> <scratch dir>
# Prints one line per command: name, exit code, seconds, last output line.
set -u
B=$1; S=$2; mkdir -p "$S"
export PYTHONPATH=$B/cam_live/src PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 HF_HOME=/workspace/.hf_home
export CAM_LIVE_HOME=$S/home CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock OMP_NUM_THREADS=4
P=/workspace/camlive/.venv/bin/python
CL="$P -m cam_live.runtime.cli"
cd "$B"
run() { local name=$1; shift; local t0=$(date +%s); "$@" > "$S/$name.out" 2>&1; local rc=$?; local t1=$(date +%s);
        echo "$name | exit $rc | $((t1-t0)) s | $(grep -v '^\s*$' "$S/$name.out" | tail -1 | cut -c1-200)"; }
cat > "$S/debug.yaml" <<YAML
seed: 0
device: cpu
home: ""
backbone: {name: tiny, revision: "", lora_rank: 2, bridge_tokens: 2, max_text_tokens: 48}
core: {scale: debug, max_context: 48}
YAML
run doctor $CL doctor
run doctor_json $CL doctor --json
run init_no_agent $CL init --no-agent --home "$S/h_init"
run validate_live $CL validate --mode live
run test_storage $CL test --suite storage --results-dir "$S/junit"
run preflight_lab $CL run --task cam_live/tasks/lab_staging.yaml --preflight-only
run preflight_planning_accept $CL preflight --task cam_live/tasks/discord_100_planning.yaml --accept-ephemeral-storage
run preflight_staging_planning $CL preflight --task cam_live/tasks/staging/discord_100_planning_staging.yaml
run preflight_utility $CL preflight --task cam_live/tasks/utility_staging.yaml
run inspect_lab $CL inspect-harness --lab
run run_lab $CL run --task cam_live/tasks/lab_staging.yaml --inproc --foreground --max-iterations 4 --config "$S/debug.yaml" --run-dir "$S/run_lab" --no-doctor
run status $CL status --run-dir "$S/run_lab"
run journal $CL journal --run-dir "$S/run_lab"
run plan_report $CL plan-report --run-dir "$S/run_lab" --out "$S/plan.md"
run export_ckpt $CL export-checkpoint --run-dir "$S/run_lab" --out "$S/export1"
run eval_transfer $CL evaluate-transfer --checkpoint "$S/export1" --baseline "$S/export1" --config "$S/debug.yaml" --domains T1 --seeds 0 --lifetimes 1 --decisions 2 --jobs 2 --out "$S/transfer.json"
run prune_dry $P cam_live/tools/prune_runs.py "$S/home"
run secret_scan_noargs $P cam_live/tools/secret_scan.py
run launch_live_noargs bash cam_live/tools/launch_live.sh
run verify_completion $CL verify-completion --only IN-05,CM-13,DL-02 --quiet
run competence_help $P -m cam_live.eval.competence --help
run context_probe_help $P -m cam_live.nn.context_probe --help
run ct_replay_help $P cam_live/docs/evidence/CT/scripts/ct_replay.py --help
run authorize_help $P cam_live/tools/authorize_live.py --help
run planning_rehearsal_help $P cam_live/tools/planning_rehearsal.py --help
run validate_debug $CL validate --mode staging --debug --decisions 12 --out "$S/val_debug"
