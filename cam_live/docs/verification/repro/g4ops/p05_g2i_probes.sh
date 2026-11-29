#!/bin/bash
# G4-ops p05: re-run G2-integration probes on a git-archive copy of 2f55078 (local bare repos and fake credentials in
# p01; no network). usage: bash p05_g2i_probes.sh <copy>/cam_live <scratch dir>
C=$1; S=$2; mkdir -p "$S"; cd "$S"
export PYTHONDONTWRITEBYTECODE=1 G2I_SCRATCH=$S CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 CAM_LIVE_HOME=$S/home CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock
for p in p01_push_scan p03_storage p05_standalone p02_operator_requests p06_discord_observations; do
  echo "=== g2integration/$p"
  PYTHONPATH=$C/src:$C/tests/harness/skills nice -n 10 timeout 1500 /workspace/camlive/.venv/bin/python $C/docs/verification/repro/g2integration/$p.py 2>&1 | grep -E "^\[BROKEN|^\[HOLDS|^== |broken" | cut -c1-300
  echo "exit ${PIPESTATUS[0]}"
done
