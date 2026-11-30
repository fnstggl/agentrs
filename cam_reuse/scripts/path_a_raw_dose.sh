#!/bin/bash
# Path A best-shot consolidation: grounded mechanism facts as the teacher context, train-feature + self-posed practice
# contexts, more steps and a higher learning rate, on a subset of worlds; evaluated weights-only on held-out features.
set -e
SRC=${SRC:-/workspace/cam-reuse/experiments/pathA/frozen_all1}
C=${C:-/workspace/cam-reuse/experiments/pathA/cycle1}
STEPS=${STEPS:-120}; LR=${LR:-2e-4}; WS=${WS:-"0 1 2 3"}; TAG=${TAG:-best120tail}; EXP=${EXP:-experience_facts.json}
export HF_HOME=/workspace/cam-reuse/hf_home HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 CAM_LIVE_HOME=/workspace/cam-reuse/cam_live_home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/workspace/cam-reuse/venvs/cam-reuse/bin/python
for w in $WS; do
  [ -f $C/adapters_raw_$TAG/w$w/meta.json ] || $PY scripts/oel_consolidate.py --deploy $SRC/deploy.jsonl $C/practice_deploy.jsonl --features train,practice --experience $C/$EXP --world $w --out $C/adapters_raw_$TAG/w$w --steps $STEPS --lr $LR --seed 2 --kl-mode ${KLM:-tail}
done
WL=$(echo $WS | tr ' ' ',')
[ -f $C/eval_lora_raw_$TAG/run.json ] || $PY scripts/run_ornith_servicelab.py --mode lora --adapter $C/adapters_raw_$TAG --worlds $WL --objectives test --out $C/eval_lora_raw_$TAG --seed 11
echo BEST DONE
