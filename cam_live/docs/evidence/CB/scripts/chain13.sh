#!/bin/bash
# BB question 3: the agent-interface fix behind its flags, paired against the same CAM arm without them (B', the
# CB loop, full size Qwen3-4B + 50m core; fixed PYTHONHASHSEED and ports, objective ids and computer paths without
# the arm name, unbounded learning budget; decision-0 prompts asserted identical with pair-check --inputs-only:
# the flags change the prompt from the first page / metric observation on, not before).
# usage: chain13.sh SEED "FLAGS..."   (FLAGS = --set agent.X=Y ...)
CB=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/CB
R=/workspace/camlive/runs/cam_live/cb/bb
SNAP=$CB/snapBB3
SEED=${1:-0}
FIX=${2:-}
while pgrep -f "^/bin/bash ./chain1[12].sh" >/dev/null; do sleep 20; done
cd /workspace/camlive
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock PYTHONPATH=$SNAP/cam_live/src \
  CAM_LIVE_HOME=$CB/home OMP_NUM_THREADS=4 PYTHONHASHSEED=0 HF_HOME=/workspace/.hf_home \
  CAM_LIVE_EVAL_COMMIT="$(cat $SNAP/COMMIT)" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wait_mem() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$1" ]; do sleep 30; done; }
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/chain.log; }
run() { log "start $*"; nice -n 10 .venv/bin/python -m cam_live.eval.competence run "$@" >> $R/chain.log 2>&1; log "end rc=$? $*"; }
PLAN="MECH:7,CU:record_item,SW:rle,WEBFACT:0,PLANDOC:staging"
COMMON="--arm Bp --paired --seed $SEED --plan $PLAN --decisions 10 --plan-decisions 20 --learn-budget-s 1e9
  --lease-hold-s 840 --hold-s 12000 --objective-s 4000 --no-save --set agent.keep_prompts=true --root $R"
wait_mem 14000
run $COMMON --arm-name BB0 --out $R/BB0_s$SEED.json
wait_mem 14000
run $COMMON --arm-name BBF --out $R/BBF_s$SEED.json $FIX
.venv/bin/python -m cam_live.eval.competence pair-check --inputs-only --strip "[page text],[metric]" \
  $R/BB0_s$SEED.json $R/BBF_s$SEED.json \
  --out $R/pair_BB0_BBF_s$SEED.json >> $R/chain.log 2>&1
log "pair-check rc=$?"
log "chain13 done"
