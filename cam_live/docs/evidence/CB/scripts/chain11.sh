#!/bin/bash
# BB question 1 (a)-(d): exact proposer prompts of a paired B' run (keep_prompts; CB2's EV1 digest lines on, so the
# default digest is the same prompt without them), then the same prompts offline to Qwen3-4B (variants), Qwen3-8B
# and Qwen3-1.7B. Code: a snapshot of HEAD plus this workstream's files (the shared worktree carries other agents'
# uncommitted edits). GPU: the runtime's lease / bb_offline's lease, <= 840 s per hold.
CB=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/CB
R=/workspace/camlive/runs/cam_live/cb/bb
SNAP=$CB/snapBB
S=/workspace/camlive/cam_live/docs/evidence/CB/scripts/bb_offline.py
mkdir -p $R
cd /workspace/camlive
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock PYTHONPATH=$SNAP/cam_live/src \
  CAM_LIVE_HOME=$CB/home OMP_NUM_THREADS=4 PYTHONHASHSEED=0 HF_HOME=/workspace/.hf_home \
  CAM_LIVE_EVAL_COMMIT="$(cat $SNAP/COMMIT)" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# the lock serialises compute, not memory (other tenants keep their models resident): wait for room first
wait_mem() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$1" ]; do sleep 30; done; }
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/chain.log; }
run() { log "start $*"; nice -n 10 .venv/bin/python -m cam_live.eval.competence run "$@" >> $R/chain.log 2>&1; log "end rc=$? $*"; }
EV="--set agent.proposer_resources=true --set agent.proposer_evidence_chars=1500 --set agent.keep_prompts=true"
wait_mem 14000
run --arm Bp --paired --seed 0 --plan "MECH:7,CU:record_item,WEBFACT:0" --decisions 8 \
  --learn-budget-s 1e9 --lease-hold-s 840 --hold-s 6000 --objective-s 3000 --no-save $EV \
  --arm-name BBD --root $R --out $R/BBD_s0.json
# the planning task's staging services have fixed ports (18471 / 18472): not while CB3's last run uses them
while pgrep -f "thinking_arm.py run --arm Bp" >/dev/null; do sleep 15; done
wait_mem 14000
run --arm Bp --paired --seed 0 --plan "PLANDOC:staging" --plan-decisions 8 --learn-budget-s 1e9 --lease-hold-s 840 \
  --hold-s 6000 --objective-s 3000 --no-save $EV --arm-name BBDP --root $R --out $R/BBDP_s0.json
.venv/bin/python $S extract $R/BBD_s0.json $R/BBDP_s0.json --out $R/prompts.jsonl --at 1,3,6 >> $R/chain.log 2>&1
gen() { log "gen $*"; nice -n 10 .venv/bin/python $S gen $R/prompts.jsonl "$@" >> $R/chain.log 2>&1; log "gen end rc=$?"; }
wait_mem 14000
gen --model Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c --out $R/gens_4b.jsonl \
  --variants base,no_evidence,think,freeform,no_metrics,plain,no_page,mem_summary,tools_reversed,qwen_sampling,t03,no_memory
wait_mem 21500
gen --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --out $R/gens_8b.jsonl \
  --variants base,no_evidence,think,freeform
wait_mem 8000
gen --model Qwen/Qwen3-1.7B --out $R/gens_1b7.jsonl --variants base,think
log "chain11 done"
