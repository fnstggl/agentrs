#!/bin/bash
# EU: once ckpt_orn_cq2 is saved: run layout (<run>/checkpoints/<ckpt> + <run>/learner = OC's store), OC's optimizer
# states for every unchanged parameter (eu_ckpt_optim.py), then BB's lifetime warm check under configs/ornith_live.yaml
E=/workspace/camlive/runs/cam_live/eu/ornith
until grep -q "^saved" $E/experienced2.log 2>/dev/null; do sleep 15; done
R=$E/attempt5/OC_cq_v2
mkdir -p $R/checkpoints
mv $E/experienced/ckpt_orn_cq2 $R/checkpoints/ckpt_orn_cq2
cp -a $E/snap/OC_s0/agent/learner $R/learner && rm -rf $R/learner/promoted
cd /workspace/camlive
PYTHONPATH=/workspace/camlive/cam_live/src /workspace/camlive/.venv/bin/python $E/../scripts/eu_ckpt_optim.py \
  $R/checkpoints/ckpt_orn_cq2 $E/snap/OC_s0/agent_checkpoint $R/checkpoints/ckpt_orn_cq2o > $E/v2_optim.log 2>&1
echo "$(date -u +%H:%M:%S) v2 optim rc=$?" >> $E/chain_cq.log
CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock CAM_LIVE_HOME=$E/home HF_HOME=/workspace/.hf_home \
  HF_HUB_OFFLINE=1 PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=/workspace/camlive/cam_live/src \
  .venv_ornith/bin/python cam_live/docs/evidence/CB/scripts/ornith_warm_check.py $R/checkpoints/ckpt_orn_cq2o \
  $E/warm_check_v2o.json /workspace/camlive/cam_live/configs/ornith_live.yaml > $E/warm_check_v2o.log 2>&1
echo "$(date -u +%H:%M:%S) v2 warm check rc=$?" >> $E/chain_cq.log
