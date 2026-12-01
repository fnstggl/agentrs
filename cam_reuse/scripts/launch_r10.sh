#!/bin/bash
# R10: does a value head on Ornith's contextual states predict verified consequences on held-out instances, and does
# it improve decisions when it selects among sampled candidate calls? (GPU steps via the pool.)
X=/workspace/cam-reuse/experiments/predictive/r10
PY=/workspace/cam-reuse/venvs/cam-reuse/bin/python
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD/src HF_HOME=/workspace/cam-reuse/hf_home HF_HUB_OFFLINE=1 CAM_LIVE_HOME=/workspace/cam-reuse/cam_live_home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $X
[ -f $X/collect/run.json ] && grep -q finished $X/collect/run.json || \
  $PY scripts/gpu_pool.py $X/collect.log -- $PY scripts/eval_families.py --out $X/collect --seeds 12000-12199 --reps 1 --arms frozen
[ -f $X/states.pt ] || $PY scripts/gpu_pool.py $X/extract.log -- $PY scripts/extract_states.py --stores $X/collect/experience.sqlite --out $X/states.pt --max 9000
[ -f $X/head.pt ] || $PY scripts/gpu_pool.py $X/head.log -- $PY scripts/train_value_head.py --states $X/states.pt --out $X/heads.json --save $X/head.pt
$PY scripts/gpu_pool.py $X/rerank.log -- $PY scripts/eval_rerank.py --head $X/head.pt --out $X/rerank --seeds 30000-30015 --n 4
$PY scripts/families_report.py --episodes $X/rerank/episodes.jsonl --ref first --md $X/report_rerank.md --title "R10 - value-head selection among 4 samples, test instances"
echo "R10 DONE $(date)" >> $X/done.txt
