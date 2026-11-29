#!/bin/bash
# BB question 1, second pass: (1) a clean dump of WEBFACT / MECH / CU prompts (fresh paired run directory, the
# OOM guard, no stale interface from another computer; the first dump's MECH #3 prompt showed the WEBFACT page),
# (2) the tool-format variants (argument lists as text; optional arguments only with a real value) for Qwen3-4B /
# Qwen3-8B on every prompt, (3) the first-pass variants on the new prompts.
CB=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/CB
R=/workspace/camlive/runs/cam_live/cb/bb
SNAP=$CB/snapBB
S=/workspace/camlive/cam_live/docs/evidence/CB/scripts/bb_offline.py
while pgrep -f "^/bin/bash ./chain1[12].sh" >/dev/null; do sleep 20; done
cd /workspace/camlive
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock PYTHONPATH=$SNAP/cam_live/src \
  CAM_LIVE_HOME=$CB/home OMP_NUM_THREADS=4 PYTHONHASHSEED=0 HF_HOME=/workspace/.hf_home \
  CAM_LIVE_EVAL_COMMIT="$(cat $SNAP/COMMIT)" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wait_mem() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$1" ]; do sleep 30; done; }
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/chain.log; }
run() { log "start $*"; nice -n 10 .venv/bin/python -m cam_live.eval.competence run "$@" >> $R/chain.log 2>&1; log "end rc=$? $*"; }
gen() { log "gen $*"; nice -n 10 .venv/bin/python $S gen "$@" >> $R/chain.log 2>&1; log "gen end rc=$?"; }
EV="--set agent.proposer_resources=true --set agent.proposer_evidence_chars=1500 --set agent.keep_prompts=true"
wait_mem 14000
run --arm Bp --paired --seed 0 --plan "WEBFACT:0,MECH:7,CU:record_item" --decisions 8 --learn-budget-s 1e9 \
  --lease-hold-s 840 --hold-s 6000 --objective-s 3000 --no-save $EV --arm-name BBD2 --root $R --out $R/BBD2_s0.json
.venv/bin/python $S extract $R/BBD2_s0.json --out $R/prompts2.jsonl --at 1,3,6 >> $R/chain.log 2>&1
grep PLANDOC $R/prompts.jsonl >> $R/prompts2.jsonl
# generations already made for the same (model, prompt, variant) are kept, not repeated
grep '"pid": "PLANDOC' $R/gens_4b.jsonl >> $R/gens2_4b.jsonl
grep '"pid": "PLANDOC' $R/gens_8b.jsonl >> $R/gens2_8b.jsonl
V4="base,no_evidence,think,freeform,no_metrics,plain,tools_prose,omit_optional,mem_summary,no_memory,tools_reversed"
wait_mem 14000
gen $R/prompts2.jsonl --model Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c \
  --out $R/gens2_4b.jsonl --variants $V4
wait_mem 21500
gen $R/prompts2.jsonl --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --out $R/gens2_8b.jsonl --variants base,no_evidence,think,freeform,tools_prose,omit_optional
log "chain14 done"
