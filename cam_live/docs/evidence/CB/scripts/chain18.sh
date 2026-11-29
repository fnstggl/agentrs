#!/bin/bash
# BB / Workstream A, question 2 live: frozen backbones as arm A (they write every action themselves; no CAM
# selection or learning) on identical tools / objectives / information, paired (fixed PYTHONHASHSEED and ports,
# arm-independent ids and paths; decision-0 inputs asserted identical with pair-check --inputs-only, which compares
# the format-independent inputs hash). Same budgets for every model: one sample per attempt (up to 3), reasoning
# budget 512 tokens when on, answer budget 384 tokens.
#   F4C  Qwen3-4B, CAM's prompt format, no reasoning       (what CAM's arm A does today)
#   F4N  Qwen3-4B, native tool-call format + its thinking  (Qwen3-4B in its own best format)
#   NBN  Nanbeige4.2-3B, native tool-call format + its thinking (own venv, reviewed remote code, python -I)
CB=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/CB
R=/workspace/camlive/runs/cam_live/cb/bb
SNAP=$CB/snapBB3
SEED=${1:-0}
while pgrep -f "^/bin/bash ./chain1[56].sh" >/dev/null; do sleep 20; done
cd /workspace/camlive
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock PYTHONPATH=$SNAP/cam_live/src \
  CAM_LIVE_HOME=$CB/home OMP_NUM_THREADS=4 PYTHONHASHSEED=0 HF_HOME=/workspace/.hf_home \
  CAM_LIVE_EVAL_COMMIT="$(cat $SNAP/COMMIT)" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wait_mem() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$1" ]; do sleep 30; done; }
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/chain.log; }
PLAN="MECH:7,CU:record_item,SW:rle,WEBFACT:0,PLANDOC:staging"
COMMON="--arm A --paired --seed $SEED --plan $PLAN --decisions 8 --plan-decisions 12 --lease-hold-s 840 --hold-s 9000
  --objective-s 4000 --no-save --set agent.operator_requests=passive --root $R"
run() { log "start $*"; nice -n 10 .venv/bin/python -m cam_live.eval.competence run "$@" >> $R/chain.log 2>&1; log "end rc=$? $*"; }
Q4="Qwen/Qwen3-4B@1cfa9a7208912126459214e8b04321603b3df60c"
wait_mem 10000
run $COMMON --arm-name F4C --out $R/F4C_s$SEED.json --generator $Q4 --gen-format cam
wait_mem 10000
run $COMMON --arm-name F4N --out $R/F4N_s$SEED.json --generator $Q4 --gen-format native --gen-think 512
wait_mem 10000
log "start NBN"
nice -n 10 /workspace/camlive/.venv_nanbeige/bin/python -I /workspace/camlive/cam_live/docs/evidence/CB/scripts/run_isolated.py \
  $SNAP/cam_live/src run $COMMON --arm-name NBN --out $R/NBN_s$SEED.json --gen-format native --gen-think 512 \
  --generator Nanbeige/Nanbeige4.2-3B@b82e54bd609793562a75cbf9337970a93369eab5 --gen-remote-code >> $R/chain.log 2>&1
log "end rc=$? NBN"
.venv/bin/python -m cam_live.eval.competence pair-check --inputs-only $R/F4C_s$SEED.json $R/F4N_s$SEED.json \
  $R/NBN_s$SEED.json --out $R/pair_F_s$SEED.json >> $R/chain.log 2>&1
log "pair-check rc=$?"
log "chain18 done"
