#!/bin/bash
# BB / Workstream A queue after the coordinator's 07:40 plan (replaces chain24): Ornith PLANDOC diagnosis; the signed
# read-only real-web research objectives 1-4 for ORN / F4N / F4C (arm A, paired); CAM's full loop on Ornith
# (B' with the native proposer format, then LA's calibrated_residual arm C) on SW / WEBFACT / MECH / CU / RESEARCH:1;
# then the Qwen3-4B B' pairs (native vs CAM format; page text + digest exclusion) and Nanbeige.
CB=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/CB
R=/workspace/camlive/runs/cam_live/cb/bb
SNAP=$CB/snapBB7
S=/workspace/camlive/cam_live/docs/evidence/CB/scripts
SEED=0
until grep -q "chain25 done" $R/chain.log; do sleep 30; done          # the full-size Ornith-in-CAM check first
cd /workspace/camlive
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock PYTHONPATH=$SNAP/cam_live/src \
  CAM_LIVE_HOME=$CB/home OMP_NUM_THREADS=4 PYTHONHASHSEED=0 HF_HOME=/workspace/.hf_home \
  CAM_LIVE_EVAL_COMMIT="$(cat $SNAP/COMMIT)" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wait_mem() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$1" ]; do sleep 30; done; }
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/chain.log; }
arm() { log "start $1"; shift; nice -n 10 "$@" >> $R/chain.log 2>&1; log "end rc=$? $(echo "$*" | cut -c1-160)"; }
ORNV=/workspace/camlive/.venv_ornith/bin/python
ORN="--generator ornith-ai/Ornith-1.5-9B@489cb97981b8654bcfcf30ce1f94ed1b62e07b53 --gen-format native --gen-think 512"
Q4="Qwen/Qwen3-4B@1cfa9a7208912126459214e8b04321603b3df60c"
A="--arm A --paired --seed $SEED --lease-hold-s 840 --hold-s 20000 --objective-s 4000 --no-save --set agent.operator_requests=passive --root $R"
RES="--decisions 30 --research-task /workspace/camlive/cam_live/tasks/research/research_readonly_{n}.yaml --authorization /workspace/camlive/runs/cam_live/research/research_readonly_{n}.signed.json --operator-pub /root/.config/camlive/operator_ed25519.pub"
RPLAN="RESEARCH:1,RESEARCH:2,RESEARCH:3,RESEARCH:4"
wait_mem 19000
arm ORNP $ORNV -m cam_live.eval.competence run $A --plan PLANDOC:staging --plan-decisions 6 --arm-name ORNP --out $R/ORNP_s$SEED.json $ORN
wait_mem 19000
arm RORN $ORNV -m cam_live.eval.competence run $A --plan $RPLAN $RES --arm-name RORN --out $R/RORN_s$SEED.json $ORN
wait_mem 10000
arm RF4N .venv/bin/python -m cam_live.eval.competence run $A --plan $RPLAN $RES --arm-name RF4N --out $R/RF4N_s$SEED.json --generator $Q4 --gen-format native --gen-think 512
wait_mem 10000
arm RF4C .venv/bin/python -m cam_live.eval.competence run $A --plan $RPLAN $RES --arm-name RF4C --out $R/RF4C_s$SEED.json --generator $Q4 --gen-format cam
.venv/bin/python -m cam_live.eval.competence pair-check --inputs-only $R/RORN_s$SEED.json $R/RF4N_s$SEED.json $R/RF4C_s$SEED.json --out $R/pair_R_s$SEED.json >> $R/chain.log 2>&1
log "pair-check R rc=$?"
# CAM's full loop on Ornith (qwen3_5 backbone path, LoRA option b, native proposer; full size, persistent learning)
OB="--set backbone.name=ornith-ai/Ornith-1.5-9B --set backbone.revision=489cb97981b8654bcfcf30ce1f94ed1b62e07b53 --set backbone.loader=qwen3_5 --set backbone.lora_targets=[\"q_proj\",\"v_proj\"] --set backbone.lora_targets_linear=[\"in_proj_qkv\"] --set agent.proposer_format=native --set nn.max_prompt_tokens=16384"
OPLAN="SW:rle,WEBFACT:0,MECH:7,CU:record_item,RESEARCH:1"
OCOM="--paired --seed $SEED --plan $OPLAN --decisions 8 --learn-budget-s 1e9 --lease-hold-s 840 --hold-s 30000 --objective-s 6000 --no-save --set agent.keep_prompts=true --root $R"
wait_mem 25000
arm OBp $ORNV -m cam_live.eval.competence run --arm Bp $OCOM $OB --arm-name OBp --out $R/OBp_s$SEED.json \
  --research-task /workspace/camlive/cam_live/tasks/research/research_readonly_{n}.yaml --authorization /workspace/camlive/runs/cam_live/research/research_readonly_{n}.signed.json --operator-pub /root/.config/camlive/operator_ed25519.pub
wait_mem 25000
arm OC $ORNV -m cam_live.eval.competence run --arm C $OCOM $OB --arm-name OC --out $R/OC_s$SEED.json \
  --research-task /workspace/camlive/cam_live/tasks/research/research_readonly_{n}.yaml --authorization /workspace/camlive/runs/cam_live/research/research_readonly_{n}.signed.json --operator-pub /root/.config/camlive/operator_ed25519.pub
.venv/bin/python -m cam_live.eval.competence pair-check --inputs-only $R/OBp_s$SEED.json $R/OC_s$SEED.json --out $R/pair_O_s$SEED.json >> $R/chain.log 2>&1
log "pair-check O rc=$?"
# Qwen3-4B B' pairs (question 3 and the information pair)
PLAN="MECH:7,CU:record_item,SW:rle,WEBFACT:0,PLANDOC:staging"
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
wait_mem 10000
arm NBN /workspace/camlive/.venv_nanbeige/bin/python -I $S/run_isolated.py $SNAP/cam_live/src run $A --plan $PLAN --decisions 8 --plan-decisions 12 \
  --arm-name NBN --out $R/NBN_s$SEED.json --gen-format native --gen-think 512 \
  --generator Nanbeige/Nanbeige4.2-3B@b82e54bd609793562a75cbf9337970a93369eab5 --gen-remote-code
log "chain26 done"
