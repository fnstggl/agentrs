#!/bin/bash
# G4-ops p07: re-run four G2-final probes on a git-archive copy of 2f55078 and the checker's live-evidence function.
# usage: bash p07_g2final_probes.sh <copy>/cam_live <scratch dir>
C=$1; S=$2; mkdir -p "$S"; cd "$S"
for p in probe_tasks_disguise_r3 probe_assign_order probe_baseline_rejoin probe_dashboard_storage; do
  echo "=== g2final/$p"
  PYTHONDONTWRITEBYTECODE=1 G2F_SRC=$C/src G2F_SCRATCH=$S CUDA_VISIBLE_DEVICES= nice -n 10 timeout 900 /workspace/camlive/.venv/bin/python $C/docs/verification/repro/g2final/$p.py 2>&1 | grep -E "^\[BROKEN|^== " | cut -c1-400
  echo "exit ${PIPESTATUS[0]}"
done
echo "=== verify_completion._live_status (level-3 / level-4 evidence)"
cd $C && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$C/src /workspace/camlive/.venv/bin/python -c "from cam_live import verify_completion as v; import json; print(json.dumps(v._live_status(v.Paths())))"
