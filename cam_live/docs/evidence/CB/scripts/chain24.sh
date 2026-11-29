#!/bin/bash
# BB / Workstream A queue after the coordinator's go (2026-11-29 ~07:10): Ornith PLANDOC diagnosis, the signed
# read-only real-web research objective for F4C / ORN / F4N (paired), Nanbeige on the five families, question 3
# (CAM's B' loop with the native proposer format vs CAM's format) and the information pair (page text + digest
# exclusion), each paired; then the offline Ornith / Nanbeige passes.
CB=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/CB
R=/workspace/camlive/runs/cam_live/cb/bb
SNAP=$CB/snapBB3
SNAP4=$CB/snapBB4
S=/workspace/camlive/cam_live/docs/evidence/CB/scripts
SEED=0
while kill -0 3350003 2>/dev/null; do sleep 20; done              # chain22/23's F4N arm
cd /workspace/camlive
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock PYTHONPATH=$SNAP/cam_live/src \
  CAM_LIVE_HOME=$CB/home OMP_NUM_THREADS=4 PYTHONHASHSEED=0 HF_HOME=/workspace/.hf_home \
  CAM_LIVE_EVAL_COMMIT="$(cat $SNAP/COMMIT)" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wait_mem() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$1" ]; do sleep 30; done; }
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/chain.log; }
ORNV=/workspace/camlive/.venv_ornith/bin/python
ORN="--generator ornith-ai/Ornith-1.5-9B@489cb97981b8654bcfcf30ce1f94ed1b62e07b53 --gen-format native --gen-think 512"
Q4="Qwen/Qwen3-4B@1cfa9a7208912126459214e8b04321603b3df60c"
A="--arm A --paired --seed $SEED --lease-hold-s 840 --hold-s 9000 --objective-s 4000 --no-save --set agent.operator_requests=passive --root $R"
RES="--plan RESEARCH:1 --decisions 30 --research-task /workspace/camlive/cam_live/tasks/research/research_readonly_1.yaml --authorization /workspace/camlive/runs/cam_live/research/research_readonly_1.signed.json --operator-pub /root/.config/camlive/operator_ed25519.pub"
arm() { log "start $1"; shift; nice -n 10 "$@" >> $R/chain.log 2>&1; log "end rc=$? $*" | cut -c1-200; }
until grep -q "chain25 done" $R/chain.log; do sleep 30; done          # the full-size Ornith-in-CAM check first
wait_mem 19000
arm ORNP $ORNV -m cam_live.eval.competence run $A --plan PLANDOC:staging --plan-decisions 6 --arm-name ORNP --out $R/ORNP_s$SEED.json $ORN
# real-web read-only research (signed record; reads only; nothing posted)
wait_mem 19000
arm RORN $ORNV -m cam_live.eval.competence run $A $RES --arm-name RORN --out $R/RORN_s$SEED.json $ORN
wait_mem 10000
arm RF4N .venv/bin/python -m cam_live.eval.competence run $A $RES --arm-name RF4N --out $R/RF4N_s$SEED.json --generator $Q4 --gen-format native --gen-think 512
wait_mem 10000
arm RF4C .venv/bin/python -m cam_live.eval.competence run $A $RES --arm-name RF4C --out $R/RF4C_s$SEED.json --generator $Q4 --gen-format cam
.venv/bin/python -m cam_live.eval.competence pair-check --inputs-only $R/RORN_s$SEED.json $R/RF4N_s$SEED.json $R/RF4C_s$SEED.json --out $R/pair_R_s$SEED.json >> $R/chain.log 2>&1
log "pair-check R rc=$?"
# Nanbeige on the five families
PLAN="MECH:7,CU:record_item,SW:rle,WEBFACT:0,PLANDOC:staging"
wait_mem 10000
arm NBN /workspace/camlive/.venv_nanbeige/bin/python -I $S/run_isolated.py $SNAP/cam_live/src run $A --plan $PLAN --decisions 8 --plan-decisions 12 \
  --arm-name NBN --out $R/NBN_s$SEED.json --gen-format native --gen-think 512 \
  --generator Nanbeige/Nanbeige4.2-3B@b82e54bd609793562a75cbf9337970a93369eab5 --gen-remote-code
.venv/bin/python -m cam_live.eval.competence pair-check --inputs-only $R/F4C_s$SEED.json $R/ORN_s$SEED.json $R/F4N_s$SEED.json $R/NBN_s$SEED.json --out $R/pair_F_s$SEED.json >> $R/chain.log 2>&1
log "pair-check F rc=$?"
# question 3 and the information pair: CAM's B' loop (full size Qwen3-4B + 50m core), HEAD code
export PYTHONPATH=$SNAP4/cam_live/src CAM_LIVE_EVAL_COMMIT="$(cat $SNAP4/COMMIT)"
B="--arm Bp --paired --seed $SEED --plan $PLAN --decisions 8 --plan-decisions 12 --learn-budget-s 1e9 --lease-hold-s 840 --hold-s 12000 --objective-s 4000 --no-save --set agent.keep_prompts=true --root $R"
wait_mem 12000
arm BB0 .venv/bin/python -m cam_live.eval.competence run $B --arm-name BB0 --out $R/BB0_s$SEED.json
wait_mem 12000
arm BBN .venv/bin/python -m cam_live.eval.competence run $B --arm-name BBN --out $R/BBN_s$SEED.json --set agent.proposer_format=native --set nn.max_prompt_tokens=16384
wait_mem 12000
arm BBT .venv/bin/python -m cam_live.eval.competence run $B --arm-name BBT --out $R/BBT_s$SEED.json --set agent.proposer_page_text_chars=1500 --set agent.proposer_digest_exclude=metric
.venv/bin/python -m cam_live.eval.competence pair-check --inputs-only $R/BB0_s$SEED.json $R/BBN_s$SEED.json --out $R/pair_BB0_BBN_s$SEED.json >> $R/chain.log 2>&1
.venv/bin/python -m cam_live.eval.competence pair-check --inputs-only --strip "[page text],[metric]" $R/BB0_s$SEED.json $R/BBT_s$SEED.json --out $R/pair_BB0_BBT_s$SEED.json >> $R/chain.log 2>&1
log "pair-check BB rc=$?"
export PYTHONPATH=$SNAP/cam_live/src
wait_mem 19000
log "gen ornith offline"
nice -n 10 $ORNV $S/bb_offline.py gen $R/prompts.jsonl --model ornith-ai/Ornith-1.5-9B --revision 489cb97981b8654bcfcf30ce1f94ed1b62e07b53 --out $R/gens_ornith.jsonl --variants base,native,native_think,think >> $R/chain.log 2>&1
wait_mem 10000
log "gen nanbeige"
nice -n 10 /workspace/camlive/.venv_nanbeige/bin/python -I $S/bb_offline.py gen $R/prompts.jsonl --model Nanbeige/Nanbeige4.2-3B --revision b82e54bd609793562a75cbf9337970a93369eab5 --remote-code --out $R/gens_nanbeige.jsonl --variants base,native,native_think,think --seq-samples >> $R/chain.log 2>&1
log "chain24 done"
