#!/bin/bash
# BB / Workstream A, question 2 live (chain19 continued after the Ornith speed test; ORN follows once its
# generation speed is fixed): frozen backbones as arm A on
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
while pgrep -f "orn_speed.py" >/dev/null; do sleep 20; done      # the Ornith speed test
cd /workspace/camlive
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock PYTHONPATH=$SNAP/cam_live/src \
  CAM_LIVE_HOME=$CB/home OMP_NUM_THREADS=4 PYTHONHASHSEED=0 HF_HOME=/workspace/.hf_home \
  CAM_LIVE_EVAL_COMMIT="$(cat $SNAP/COMMIT)" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wait_mem() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$1" ]; do sleep 30; done; }
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/chain.log; }
PLAN="MECH:7,CU:record_item,SW:rle,WEBFACT:0,PLANDOC:staging"
COMMON="--arm A --paired --seed $SEED --plan $PLAN --decisions 8 --plan-decisions 12 --lease-hold-s 840 --hold-s 9000
  --objective-s 4000 --no-save --set agent.operator_requests=passive --root $R"
S=/workspace/camlive/cam_live/docs/evidence/CB/scripts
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
log "chain20 done"
