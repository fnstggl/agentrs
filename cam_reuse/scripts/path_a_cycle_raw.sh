#!/bin/bash
# Path A raw-trajectory comparison arms for one cycle: raw records in context (memory control) and consolidated
# with the same OEL objective (teacher context = raw records instead of extracted experience).
set -e
SRC=${SRC:-/workspace/cam-reuse/experiments/pathA/frozen_all1}
C=${C:-/workspace/cam-reuse/experiments/pathA/cycle1}
STEPS=${STEPS:-30}; LR=${LR:-1e-4}
export HF_HOME=/workspace/cam-reuse/hf_home HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 CAM_LIVE_HOME=/workspace/cam-reuse/cam_live_home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/workspace/cam-reuse/venvs/cam-reuse/bin/python
[ -f $C/experience_raw.json ] || $PY scripts/build_raw_experience.py --rounds $SRC/rounds.jsonl --features train --out $C/experience_raw.json
[ -f $C/eval_memory_raw/run.json ] || $PY scripts/run_ornith_servicelab.py --mode memory --experience $C/experience_raw.json --worlds 0-7 --objectives test --out $C/eval_memory_raw --seed 11
for w in 0 1 2 3 4 5 6 7; do
  [ -f $C/adapters_raw/w$w/meta.json ] || $PY scripts/oel_consolidate.py --deploy $SRC/deploy.jsonl --features train --experience $C/experience_raw.json --world $w --out $C/adapters_raw/w$w --steps $STEPS --lr $LR
done
[ -f $C/eval_lora_raw/run.json ] || $PY scripts/run_ornith_servicelab.py --mode lora --adapter $C/adapters_raw --worlds 0-7 --objectives test --out $C/eval_lora_raw --seed 11
echo RAW DONE
