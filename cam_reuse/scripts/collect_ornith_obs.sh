#!/bin/bash
# Ornith (frozen) experience in Path B's training worlds (observational data for the numerical core) and the frozen
# baseline on worlds 8-15 (Path B's observational-run evaluation worlds).
set -e
X=/workspace/cam-reuse/experiments
export HF_HOME=/workspace/cam-reuse/hf_home HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 CAM_LIVE_HOME=/workspace/cam-reuse/cam_live_home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/workspace/cam-reuse/venvs/cam-reuse/bin/python
# higher priority first: Path A practice-context consolidation (R2d)
bash scripts/path_a_practice.sh > /workspace/cam-reuse/experiments/pathA/practice.log 2>&1 || true
[ -f /workspace/cam-reuse/experiments/pathA/lifetime_facts/run.json ] && grep -q finished /workspace/cam-reuse/experiments/pathA/lifetime_facts/run.json || $PY scripts/run_ornith_lifetime.py --worlds 0-7 --objectives all1 --memory facts --out /workspace/cam-reuse/experiments/pathA/lifetime_facts > /workspace/cam-reuse/experiments/pathA/lifetime_facts.log 2>&1 || true
# dose ablation of the best-shot recipe: facts teacher + practice contexts + tail KL, 30 steps (vs 120), worlds 0-3
STEPS=30 TAG=best30tail WS="0 1 2 3" bash scripts/path_a_raw_dose.sh > /workspace/cam-reuse/experiments/pathA/best30tail.log 2>&1 || true
[ -f $X/baselines/frozen_w8-15/run.json ] || $PY scripts/run_ornith_servicelab.py --mode frozen --worlds 8-15 --objectives all1 --out $X/baselines/frozen_w8-15 --seed 3
for blk in ${OBS_BLOCKS:-}; do   # training-world collection: opt-in (OBS_BLOCKS="100-111 112-123 124-135")
  [ -f $X/ornith_obs/w$blk/run.json ] || $PY scripts/run_ornith_servicelab.py --mode frozen --worlds $blk --objectives train2 --out $X/ornith_obs/w$blk --seed 5
done
echo OBS DONE
