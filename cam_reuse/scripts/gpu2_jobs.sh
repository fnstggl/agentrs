#!/bin/bash
# GPU 2 jobs (after CAM Live releases it): replication of the raw-memory result, mechanism-fact memory, frozen seed 3.
set -e
X=/workspace/cam-reuse/experiments/pathA
export HF_HOME=/workspace/cam-reuse/hf_home HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 CAM_LIVE_HOME=/workspace/cam-reuse/cam_live_home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/workspace/cam-reuse/venvs/cam-reuse/bin/python
[ -f $X/cycle1/eval_memory_raw_s12/run.json ] || $PY scripts/run_ornith_servicelab.py --mode memory --experience $X/cycle1/experience_raw.json --worlds 0-7 --objectives test --out $X/cycle1/eval_memory_raw_s12 --seed 12
[ -f $X/cycle1/eval_memory_raw_xworld/run.json ] || $PY scripts/run_ornith_servicelab.py --mode memory --experience $X/cycle1/experience_raw_xworld.json --worlds 0-7 --objectives test --out $X/cycle1/eval_memory_raw_xworld --seed 11
[ -f $X/cycle1/experience_facts.json ] || $PY scripts/extract_facts.py --raw $X/cycle1/experience_raw.json --out $X/cycle1/experience_facts.json
[ -f $X/cycle1/eval_memory_facts/run.json ] || $PY scripts/run_ornith_servicelab.py --mode memory --experience $X/cycle1/experience_facts.json --worlds 0-7 --objectives test --out $X/cycle1/eval_memory_facts --seed 11
[ -f $X/cycle1/eval_frozen_s12/run.json ] || $PY scripts/run_ornith_servicelab.py --mode frozen --worlds 0-7 --objectives test --out $X/cycle1/eval_frozen_s12 --seed 12
echo GPU2 DONE
