#!/bin/bash
# Path A, one OEL cycle on ServiceLab worlds 0-7 (GPU: $CUDA_VISIBLE_DEVICES, one process at a time):
#   1. extract experience (OEL textgame v4) from the frozen run's train-feature episodes, per world;
#   2. consolidate each world's experience into its own fresh LoRA (on-policy context distillation);
#   3. evaluate on the held-out features: frozen / written memory / LoRA (weights only) / LoRA of another world.
set -e
SRC=${SRC:-/workspace/cam-reuse/experiments/pathA/frozen_all1}
C=${C:-/workspace/cam-reuse/experiments/pathA/cycle1}
STEPS=${STEPS:-30}; LR=${LR:-1e-4}
export HF_HOME=/workspace/cam-reuse/hf_home HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 CAM_LIVE_HOME=/workspace/cam-reuse/cam_live_home
PY=/workspace/cam-reuse/venvs/cam-reuse/bin/python
mkdir -p $C
[ -f $C/experience.json ] || $PY scripts/oel_extract.py --rounds $SRC/rounds.jsonl --features train --out $C/experience.json
for w in 0 1 2 3 4 5 6 7; do
  [ -f $C/adapters/w$w/meta.json ] || $PY scripts/oel_consolidate.py --deploy $SRC/deploy.jsonl --features train --experience $C/experience.json --world $w --out $C/adapters/w$w --steps $STEPS --lr $LR
done
[ -f $C/eval_lora/run.json ] || $PY scripts/run_ornith_servicelab.py --mode lora --adapter $C/adapters --worlds 0-7 --objectives test --out $C/eval_lora --seed 11
[ -f $C/eval_memory/run.json ] || $PY scripts/run_ornith_servicelab.py --mode memory --experience $C/experience.json --worlds 0-7 --objectives test --out $C/eval_memory --seed 11
[ -f $C/eval_frozen/run.json ] || $PY scripts/run_ornith_servicelab.py --mode frozen --worlds 0-7 --objectives test --out $C/eval_frozen --seed 11
[ -f $C/eval_lora_xworld/run.json ] || $PY scripts/run_ornith_servicelab.py --mode lora --adapter $C/adapters --worlds 0-7 --objectives test --out $C/eval_lora_xworld --seed 11 --adapter-world-map '{"0":1,"1":2,"2":3,"3":4,"4":5,"5":6,"6":7,"7":0}'
echo CYCLE DONE
