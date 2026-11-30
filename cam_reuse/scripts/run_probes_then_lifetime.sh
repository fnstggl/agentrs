#!/bin/bash
# Forgetting probes of the existing consolidated adapters (worlds 0-3 of each set; split over GPUs 2 and 3), then the
# multi-cycle lifetime consolidation on GPUs 2,3. GPU 3 is used only once it is free (CAM Live's last arm).
export HF_HOME=/workspace/cam-reuse/hf_home HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 CAM_LIVE_HOME=/workspace/cam-reuse/cam_live_home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/workspace/cam-reuse/venvs/cam-reuse/bin/python
P=/workspace/cam-reuse/experiments/probe
w4() { echo $1/w0,$1/w1,$1/w2,$1/w3; }
CUDA_VISIBLE_DEVICES=2 $PY scripts/capability_probe.py --adapters "oel=$(w4 /workspace/cam-reuse/experiments/pathA/cycle1/adapters)" "sdpo=$(w4 /workspace/cam-reuse/experiments/pathA/sdpo1/adapters)" "raw=$(w4 /workspace/cam-reuse/experiments/pathA/cycle1/adapters_raw)" --out $P/probe_a.json > $P/probe_a.log 2>&1 &
PA=$!
until [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 3) -lt 1000 ]; do sleep 20; done
CUDA_VISIBLE_DEVICES=3 $PY scripts/capability_probe.py --adapters "raw_practice=$(w4 /workspace/cam-reuse/experiments/pathA/cycle1/adapters_raw_practice)" "facts30=$(w4 /workspace/cam-reuse/experiments/pathA/cycle1/adapters_raw_best30tail)" "facts120=$(w4 /workspace/cam-reuse/experiments/pathA/cycle1/adapters_raw_best120tail)" --out $P/probe_b.json > $P/probe_b.log 2>&1 &
PB=$!
wait $PA $PB
$PY scripts/run_lifetime_consolidate.py --out /workspace/cam-reuse/experiments/pathA/lifetime_consolidate --gpus 2,3 --worlds 0-7 --objectives all1 --block 2 --steps 30 --lr 2e-4
echo ALL DONE
