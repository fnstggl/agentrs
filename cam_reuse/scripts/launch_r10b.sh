#!/bin/bash
# R10b: value-head selection over R8's RL adapter's samples (designs/R10_predictive_value.md). GPU via the pool.
X=/workspace/cam-reuse/experiments/predictive/r10b
H=/workspace/cam-reuse/experiments/predictive/r10
PY=/workspace/cam-reuse/venvs/cam-reuse/bin/python
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD/src HF_HOME=/workspace/cam-reuse/hf_home HF_HUB_OFFLINE=1 CAM_LIVE_HOME=/workspace/cam-reuse/cam_live_home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $X
$PY scripts/gpu_pool.py $X/rerank.log -- $PY scripts/eval_rerank.py --head $H/head.pt --out $X/rerank --seeds 30000-30015 \
  --n 4 --modes first,value --adapter /workspace/cam-reuse/experiments/strategic_rl/r8/adapter_it25
$PY scripts/families_report.py --episodes $X/rerank/episodes.jsonl --ref first --md $X/report.md --title "R10b - value selection over the RL adapter's samples"
$PY - <<PYEOF
import json
a=[dict(json.loads(l), arm="frozen_first") for l in open("$H/rerank/episodes.jsonl") if json.loads(l)["mode"]=="first"]
b=[dict(json.loads(l), arm="rl_"+json.loads(l)["mode"]) for l in open("$X/rerank/episodes.jsonl")]
open("$X/combined.jsonl","w").write("".join(json.dumps(r)+"\n" for r in a+b))
PYEOF
$PY scripts/families_report.py --episodes $X/combined.jsonl --ref frozen_first --md $X/report_vs_frozen.md --title "R10b - RL (+ value) vs frozen first sample"
echo "R10b DONE $(date)" >> $X/done.txt
