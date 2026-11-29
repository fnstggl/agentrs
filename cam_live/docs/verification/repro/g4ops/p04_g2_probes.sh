#!/bin/bash
# G4-ops p04: re-run G2-runtime probes on a git-archive copy of 2f55078 (CPU).
# usage: bash p04_g2_probes.sh <copy>/cam_live <scratch dir>
C=$1; S=$2; mkdir -p "$S"; cd "$S"
for p in probe_dashboard probe_control_signed probe_preflight probe_limits_program probe_next_objective probe_verifier_live_source probe_plan_report probe_redaction; do
  echo "=== g2runtime/$p"
  PYTHONDONTWRITEBYTECODE=1 G2RT_SCRATCH=$S CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 nice -n 10 timeout 1200 /workspace/camlive/.venv/bin/python $C/docs/verification/repro/g2runtime/$p.py 2>&1 | grep -E "^\[BROKEN|^== " | cut -c1-400
  echo "exit ${PIPESTATUS[0]}"
done
