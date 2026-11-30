#!/bin/bash
# Path A: raw-context consolidation with self-posed practice contexts added (same dose as R2b: 30 steps, lr 1e-4),
# evaluated weights-only on the held-out features.
set -e
SRC=${SRC:-/workspace/cam-reuse/experiments/pathA/frozen_all1}
C=${C:-/workspace/cam-reuse/experiments/pathA/cycle1}
STEPS=${STEPS:-30}; LR=${LR:-1e-4}; TAG=${TAG:-practice}
export HF_HOME=/workspace/cam-reuse/hf_home HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 CAM_LIVE_HOME=/workspace/cam-reuse/cam_live_home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/workspace/cam-reuse/venvs/cam-reuse/bin/python
[ -f $C/practice_deploy.jsonl ] || $PY scripts/practice_contexts.py --raw $C/experience_raw.json --out $C/practice_deploy.jsonl --repeat 3
for w in 0 1 2 3 4 5 6 7; do
  [ -f $C/adapters_raw_$TAG/w$w/meta.json ] || $PY scripts/oel_consolidate.py --deploy $SRC/deploy.jsonl $C/practice_deploy.jsonl --features train,practice --experience $C/experience_raw.json --world $w --out $C/adapters_raw_$TAG/w$w --steps $STEPS --lr $LR --seed 3
done
[ -f $C/eval_lora_raw_$TAG/run.json ] || $PY scripts/run_ornith_servicelab.py --mode lora --adapter $C/adapters_raw_$TAG --worlds 0-7 --objectives test --out $C/eval_lora_raw_$TAG --seed 11
echo PRACTICE DONE
