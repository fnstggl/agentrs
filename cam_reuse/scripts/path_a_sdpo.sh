#!/bin/bash
# Path A, SDPO arm: per-world LoRA by feedback-conditioned self-distillation on the train-feature decision contexts
# of the frozen run, evaluated weights-only on the held-out features (same protocol as the OEL arms).
set -e
SRC=${SRC:-/workspace/cam-reuse/experiments/pathA/frozen_all1}
C=${C:-/workspace/cam-reuse/experiments/pathA/sdpo1}
export HF_HOME=/workspace/cam-reuse/hf_home HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 CAM_LIVE_HOME=/workspace/cam-reuse/cam_live_home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/workspace/cam-reuse/venvs/cam-reuse/bin/python
mkdir -p $C
for w in ${WORLDS:-0 1 2 3 4 5 6 7}; do
  [ -f $C/adapters/w$w/meta.json ] || $PY scripts/sdpo_consolidate.py --deploy $SRC/deploy.jsonl --features train --world $w --out $C/adapters/w$w --steps ${STEPS:-20}
done
[ -f $C/eval_lora/run.json ] || $PY scripts/run_ornith_servicelab.py --mode lora --adapter $C/adapters --worlds 0-7 --objectives test --out $C/eval_lora --seed 11
echo SDPO DONE
