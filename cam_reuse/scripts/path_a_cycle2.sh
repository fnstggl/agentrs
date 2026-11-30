#!/bin/bash
# Path A, iterative OEL (cycle 2): the cycle-1 LoRA policy acts on the train features again (no experience in
# context), its trajectories are extracted on top of cycle 1's experience, the adapter continues from cycle 1, and the
# result is evaluated weights-only on the held-out features.
set -e
SRC=${SRC:-/workspace/cam-reuse/experiments/pathA/frozen_all1}
C1=${C1:-/workspace/cam-reuse/experiments/pathA/cycle1}
C=${C:-/workspace/cam-reuse/experiments/pathA/cycle2}
STEPS=${STEPS:-30}; LR=${LR:-1e-4}
export HF_HOME=/workspace/cam-reuse/hf_home HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 CAM_LIVE_HOME=/workspace/cam-reuse/cam_live_home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/workspace/cam-reuse/venvs/cam-reuse/bin/python
mkdir -p $C
[ -f $C/deploy_train/run.json ] || $PY scripts/run_ornith_servicelab.py --mode lora --adapter $C1/adapters --worlds 0-7 --objectives train1 --out $C/deploy_train --seed 21
[ -f $C/experience.json ] || $PY scripts/oel_extract.py --rounds $C/deploy_train/rounds.jsonl --prev $C1/experience.json --out $C/experience.json --seed 1
for w in 0 1 2 3 4 5 6 7; do
  [ -f $C/adapters/w$w/meta.json ] || $PY scripts/oel_consolidate.py --deploy $SRC/deploy.jsonl $C/deploy_train/deploy.jsonl --features train --experience $C/experience.json --world $w --out $C/adapters/w$w --init-adapter $C1/adapters/w$w --steps $STEPS --lr $LR --seed 1
done
[ -f $C/eval_lora/run.json ] || $PY scripts/run_ornith_servicelab.py --mode lora --adapter $C/adapters --worlds 0-7 --objectives test --out $C/eval_lora --seed 11
[ -f $C/eval_memory/run.json ] || $PY scripts/run_ornith_servicelab.py --mode memory --experience $C/experience.json --worlds 0-7 --objectives test --out $C/eval_memory --seed 11
echo CYCLE2 DONE
