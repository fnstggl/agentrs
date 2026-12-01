#!/bin/bash
# R8: strategic RL on all three families, then evaluation on test instances (vLLM) and the capability probe.
# Every GPU step goes through the pool (GPU list in /workspace/cam-reuse/gpu_pool.txt), as priority jobs.
X=/workspace/cam-reuse/experiments/strategic_rl/r8
PY=/workspace/cam-reuse/venvs/cam-reuse/bin/python
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD/src HF_HOME=/workspace/cam-reuse/hf_home HF_HUB_OFFLINE=1 CAM_LIVE_HOME=/workspace/cam-reuse/cam_live_home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $X
until [ -f $X/state.json ] && $PY -c "import json,sys; sys.exit(0 if 'finished' in json.load(open('$X/state.json')) else 1)"; do
  $PY scripts/gpu_pool.py --priority $X/train.log -- $PY scripts/grpo_families.py --out $X --families servicelab,workshop,mech \
    --iters 25 --tasks 6 --group 8 --eval-every 5 || sleep 60
done
grep -qs finished $X/eval_test/run.json || \
  $PY scripts/gpu_pool.py --priority $X/eval.log -- $PY scripts/eval_families.py --out $X/eval_test --seeds 30000-30023 --reps 2 \
  --arms frozen rl25=$X/adapter_it25 rl15=$X/adapter_it15
$PY scripts/families_report.py --episodes $X/eval_test/episodes.jsonl --ref frozen --md $X/report_test.md --title "R8 - strategic RL, test instances"
[ -f $X/probe.json ] || $PY scripts/gpu_pool.py --priority $X/probe.log -- $PY scripts/capability_probe.py --adapters rl25=$X/adapter_it25 --out $X/probe.json
echo "R8 DONE $(date)" >> $X/done.txt
