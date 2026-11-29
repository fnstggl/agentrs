#!/bin/bash
# BB / Workstream A, question 2 live (continues chain18 after its first arm F4C): frozen backbones as arm A on
# identical tools / objectives / information, paired (decision-0 inputs asserted identical with pair-check
# --inputs-only = the format-independent inputs hash). Same budgets: one sample per attempt (up to 3), reasoning
# 512 tokens when on, answer 384 tokens.
#   ORN  Ornith-1.5-9B, native tool-call format + its thinking (own venv: flash-linear-attention kernels)
#   F4N  Qwen3-4B, native tool-call format + its thinking
#   NBN  Nanbeige4.2-3B, native tool-call format + its thinking (own venv, transformers 4.57.6, reviewed remote
#        code at the pinned revision, python -I: string hashing stays randomized there - recorded)
# then the Ornith timing with the kernels and Ornith offline on the dumped prompts.
CB=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/CB
R=/workspace/camlive/runs/cam_live/cb/bb
SNAP=$CB/snapBB3
S=/workspace/camlive/cam_live/docs/evidence/CB/scripts
SEED=${1:-0}
while kill -0 3269561 2>/dev/null; do sleep 20; done           # chain18's F4C arm
cd /workspace/camlive
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock PYTHONPATH=$SNAP/cam_live/src \
  CAM_LIVE_HOME=$CB/home OMP_NUM_THREADS=4 PYTHONHASHSEED=0 HF_HOME=/workspace/.hf_home \
  CAM_LIVE_EVAL_COMMIT="$(cat $SNAP/COMMIT)" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wait_mem() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$1" ]; do sleep 30; done; }
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/chain.log; }
PLAN="MECH:7,CU:record_item,SW:rle,WEBFACT:0,PLANDOC:staging"
COMMON="--arm A --paired --seed $SEED --plan $PLAN --decisions 8 --plan-decisions 12 --lease-hold-s 840 --hold-s 9000
  --objective-s 4000 --no-save --set agent.operator_requests=passive --root $R"
ORNV=/workspace/camlive/.venv_ornith/bin/python
wait_mem 21000
log "ornith timing (fla)"
(cd $S && ORN_TIMING_OUT=ornith_timing_fla.json nice -n 10 $ORNV ornith_timing.py >> $R/chain.log 2>&1)
log "start ORN"
nice -n 10 $ORNV -m cam_live.eval.competence run $COMMON --arm-name ORN --out $R/ORN_s$SEED.json --gen-format native \
  --gen-think 512 --generator ornith-ai/Ornith-1.5-9B@489cb97981b8654bcfcf30ce1f94ed1b62e07b53 >> $R/chain.log 2>&1
log "end rc=$? ORN"
wait_mem 10000
log "start F4N"
nice -n 10 .venv/bin/python -m cam_live.eval.competence run $COMMON --arm-name F4N --out $R/F4N_s$SEED.json \
  --generator Qwen/Qwen3-4B@1cfa9a7208912126459214e8b04321603b3df60c --gen-format native --gen-think 512 >> $R/chain.log 2>&1
log "end rc=$? F4N"
wait_mem 10000
log "start NBN"
nice -n 10 /workspace/camlive/.venv_nanbeige/bin/python -I $S/run_isolated.py $SNAP/cam_live/src run $COMMON \
  --arm-name NBN --out $R/NBN_s$SEED.json --gen-format native --gen-think 512 \
  --generator Nanbeige/Nanbeige4.2-3B@b82e54bd609793562a75cbf9337970a93369eab5 --gen-remote-code >> $R/chain.log 2>&1
log "end rc=$? NBN"
.venv/bin/python -m cam_live.eval.competence pair-check --inputs-only $R/F4C_s$SEED.json $R/ORN_s$SEED.json \
  $R/F4N_s$SEED.json $R/NBN_s$SEED.json --out $R/pair_F_s$SEED.json >> $R/chain.log 2>&1
log "pair-check rc=$?"
wait_mem 21000
log "gen ornith offline"
nice -n 10 $ORNV $S/bb_offline.py gen $R/prompts.jsonl --model ornith-ai/Ornith-1.5-9B \
  --revision 489cb97981b8654bcfcf30ce1f94ed1b62e07b53 --out $R/gens_ornith.jsonl \
  --variants base,native,native_think,think >> $R/chain.log 2>&1
log "gen end rc=$? ornith"
wait_mem 10000
log "gen nanbeige"
nice -n 10 /workspace/camlive/.venv_nanbeige/bin/python -I $S/bb_offline.py gen $R/prompts.jsonl \
  --model Nanbeige/Nanbeige4.2-3B --revision b82e54bd609793562a75cbf9337970a93369eab5 --remote-code \
  --out $R/gens_nanbeige.jsonl --variants base,native,native_think,think --seq-samples >> $R/chain.log 2>&1
log "gen end rc=$? nanbeige"
log "chain19 done"
