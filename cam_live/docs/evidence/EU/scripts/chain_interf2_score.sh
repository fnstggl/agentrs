#!/bin/bash
cd /workspace/camlive
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONHASHSEED=0 OMP_NUM_THREADS=4
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock HF_HOME=/workspace/.hf_home
E=/workspace/camlive/runs/cam_live/eu
R=$E/interf2
CK=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/LA/keep/Cr2_s1_final_ckpt/weights
until grep -q "done" $R/chain.log; do sleep 15; done
for k in 1 2 3; do
  /workspace/camlive/.venv/bin/python $E/scripts/eu_interf_score.py $R/score_cr2.json $R/cap_cr2.pkl \
    CR2=$CK/semantic_adapters.safetensors,$CK/buffers.safetensors >> $R/score.log 2>&1
done
cd $E && EU_WORLD=1 /workspace/camlive/.venv/bin/python scripts/eu_interf_report.py interf2/score_cr2.json > interf2/report.md 2> interf2/report.json
echo "$(date -u +%H:%M:%S) scored" >> $R/chain.log
