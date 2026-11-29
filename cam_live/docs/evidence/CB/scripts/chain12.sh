#!/bin/bash
# BB question 2: arm A (the frozen pretrained backbone writes the next action itself; no CAM selection or learning)
# with Qwen3-4B and with Qwen3-8B on identical tools / observations / prompts, paired (fixed PYTHONHASHSEED and
# ports, objective ids and computer paths without the arm name; decision-0 prompts asserted identical with
# competence pair-check --inputs-only). Objectives: MECH, CU, SW, WEBFACT (new: a fact on a linked page, recorded
# to answer.txt) and the staging planning task with the content web (PLANDOC).
CB=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/CB
R=/workspace/camlive/runs/cam_live/cb/bb
SNAP=$CB/snapBB
SEED=${1:-0}
while pgrep -f "^/bin/bash ./chain11.sh" >/dev/null; do sleep 20; done
mkdir -p $R
cd /workspace/camlive
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock PYTHONPATH=$SNAP/cam_live/src \
  CAM_LIVE_HOME=$CB/home OMP_NUM_THREADS=4 PYTHONHASHSEED=0 HF_HOME=/workspace/.hf_home \
  CAM_LIVE_EVAL_COMMIT="$(cat $SNAP/COMMIT)" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# the lock serialises compute, not memory (other tenants keep their models resident): wait for room first
wait_mem() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$1" ]; do sleep 30; done; }
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/chain.log; }
run() { log "start $*"; nice -n 10 .venv/bin/python -m cam_live.eval.competence run "$@" >> $R/chain.log 2>&1; log "end rc=$? $*"; }
PLAN="MECH:7,CU:record_item,SW:rle,WEBFACT:0,PLANDOC:staging"
COMMON="--arm A --paired --seed $SEED --plan $PLAN --decisions 10 --plan-decisions 20 --lease-hold-s 840 --hold-s 9000
  --objective-s 3000 --no-save --set agent.operator_requests=passive --set agent.keep_prompts=true --root $R"
wait_mem 14000
run $COMMON --arm-name A4 --out $R/A4_s$SEED.json
wait_mem 21500
run $COMMON --arm-name A8 --out $R/A8_s$SEED.json --set backbone.name=Qwen/Qwen3-8B \
  --set backbone.revision=b968826d9c46dd6066d109eabc6255188de91218
.venv/bin/python -m cam_live.eval.competence pair-check --inputs-only $R/A4_s$SEED.json $R/A8_s$SEED.json \
  --out $R/pair_A4_A8_s$SEED.json >> $R/chain.log 2>&1
log "pair-check rc=$?"
log "chain12 done"
