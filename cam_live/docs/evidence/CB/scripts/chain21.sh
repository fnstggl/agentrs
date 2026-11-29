#!/bin/bash
# BB question 3: CAM (arm B', the CB loop, full size Qwen3-4B + 50m core) with its proposer in the backbone's native
# agent format (agent.proposer_format=native; prompt window 16384 for the longer native prompt) against the same arm
# in CAM's JSON-lines format, paired (fixed PYTHONHASHSEED and ports, arm-independent ids and paths, unbounded
# learning budget; decision-0 inputs asserted identical with pair-check --inputs-only = the format-independent
# inputs hash). usage: chain21.sh SEED
CB=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/CB
R=/workspace/camlive/runs/cam_live/cb/bb
SNAP=$CB/snapBB4
SEED=${1:-0}
FIX=${2:-}
until grep -q "chain20 done" /workspace/camlive/runs/cam_live/cb/bb/chain.log; do sleep 30; done
cd /workspace/camlive
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock PYTHONPATH=$SNAP/cam_live/src \
  CAM_LIVE_HOME=$CB/home OMP_NUM_THREADS=4 PYTHONHASHSEED=0 HF_HOME=/workspace/.hf_home \
  CAM_LIVE_EVAL_COMMIT="$(cat $SNAP/COMMIT)" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wait_mem() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$1" ]; do sleep 30; done; }
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/chain.log; }
run() { log "start $*"; nice -n 10 .venv/bin/python -m cam_live.eval.competence run "$@" >> $R/chain.log 2>&1; log "end rc=$? $*"; }
PLAN="MECH:7,CU:record_item,SW:rle,WEBFACT:0,PLANDOC:staging"
COMMON="--arm Bp --paired --seed $SEED --plan $PLAN --decisions 8 --plan-decisions 12 --learn-budget-s 1e9
  --lease-hold-s 840 --hold-s 12000 --objective-s 4000 --no-save --set agent.keep_prompts=true --root $R"
wait_mem 12000
run $COMMON --arm-name BB0 --out $R/BB0_s$SEED.json
wait_mem 12000
run $COMMON --arm-name BBN --out $R/BBN_s$SEED.json $FIX
.venv/bin/python -m cam_live.eval.competence pair-check --inputs-only \
  $R/BB0_s$SEED.json $R/BBN_s$SEED.json \
  --out $R/pair_BB0_BBN_s$SEED.json >> $R/chain.log 2>&1
log "pair-check rc=$?"
log "chain21 done"
