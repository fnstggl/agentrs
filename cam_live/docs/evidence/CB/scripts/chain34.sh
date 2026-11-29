#!/bin/bash
# BB / Workstream A queue: chain34 = chain33 with OC before OBp (OC's final checkpoint is what live attempt 5
# warm-starts from at ~18:00; each CAM-on-Ornith arm takes ~2-3 h on the shared GPU). chain33 replaced chain32 while its RF4N arm ran (pid 3520866, left running) - live attempt 5
# (coordinator 2026-11-29): the CAM-on-Ornith pair OBp -> OC runs on configs/ornith_live.yaml (eval.competence
# --config: exactly the live configuration, incl. EU's consequence head with the refresh, so OC's final checkpoint
# warm-starts the live run in lifetime mode) on snapBB12 (1a2cbec0); NBN last (skipped if time is short).
# (chain32 replaced chain31 while its RORNT arm ran (pid 3497078, left running):
# * every later arm runs on snapBB11 (4b13a738: competence's lease offloads in every wait - the objective-start wait
#   carries the offload hook, the walk starts at OffloadRoot; RORN never offloaded);
# * after RORNT a gate: the coordinator lets EU's Ornith embedding (~19 GB) in first - the queue goes on when
#   R/gate_go exists (at most 60 min);
# * the research scores are computed with the current tree's eval code (the per-definition reading).
# (chain31: chain30 reordered while it waited for RORN - research 2 and 3 also failed on the 600-
# character digest of the reads, so the information arm on the real web comes first: it decides whether the
# failure is information or capability before the CAM-on-Ornith runs; optional extra settings for that pair are
# read from R/o_extra.flags when it starts - written by hand after RORNT, recorded in the log). Otherwise as chain30:
# (chain30 replaced chain29 while it waited for RORN; as chain29, except
# * the CAM-on-Ornith pair, the Qwen3-4B B' pairs and RORNT run on snapBB10 (f5db96e8 = snapBB9 + the
#   agent.proposer_read_text_chars option, off by default);
# * RORNT is the information arm on the real web: the current page's text (1500), the newest read in full (4000,
#   proposer_read_text_chars: RORN research 2 never saw the boiling point its 4000-character read returned - the
#   digest kept 600 characters), the executors' bookkeeping lines left out. Its live verifier is the corrected one
#   (metric lines are excluded from its digest; only a success stop differs) - every arm re-scored offline alike.
# * RF4N / RF4C stay on snapBB8 with RORN (the arm-A research series); BBT is the same information arm on staging.
CB=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/CB
R=/workspace/camlive/runs/cam_live/cb/bb
S8=$CB/snapBB12
S9=$CB/snapBB12
S=/workspace/camlive/cam_live/docs/evidence/CB/scripts
SEED=0

cd /workspace/camlive
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock CAM_LIVE_HOME=$CB/home OMP_NUM_THREADS=4 \
  PYTHONHASHSEED=0 HF_HOME=/workspace/.hf_home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wait_mem() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$1" ]; do sleep 30; done; }
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/chain.log; }
arm() { local snap=$1; log "start $2 ($(cat $snap/COMMIT))"; local n=$2; shift 2
  env PYTHONPATH=$snap/cam_live/src CAM_LIVE_EVAL_COMMIT="$(cat $snap/COMMIT)" nice -n 10 "$@" >> $R/chain.log 2>&1
  log "end rc=$? $n"; }
py8() { env PYTHONPATH=$S8/cam_live/src "$@"; }
ORNV=/workspace/camlive/.venv_ornith/bin/python
ORN="--generator ornith-ai/Ornith-1.5-9B@489cb97981b8654bcfcf30ce1f94ed1b62e07b53 --gen-format native --gen-think 512"
Q4="Qwen/Qwen3-4B@1cfa9a7208912126459214e8b04321603b3df60c"
A="--arm A --paired --seed $SEED --lease-hold-s 840 --hold-s 20000 --objective-s 4000 --no-save --set agent.operator_requests=passive --root $R"
AUTH="--research-task /workspace/camlive/cam_live/tasks/research/research_readonly_{n}.yaml --authorization /workspace/camlive/runs/cam_live/research/research_readonly_{n}.signed.json --operator-pub /root/.config/camlive/operator_ed25519.pub"
RES="--decisions 30 $AUTH"
RPLAN="RESEARCH:1,RESEARCH:2,RESEARCH:3,RESEARCH:4"
prune() { find "$1" -mindepth 2 -maxdepth 2 -type d -name checkpoints -prune -exec rm -rf {} + 2>/dev/null; log "pruned runtime checkpoints of $1 (kept agent_checkpoint and agent/learner)"; }
score() { env PYTHONPATH=/workspace/camlive/cam_live/src .venv/bin/python $S/bb_research_score.py $R/research_scores.json $R/RORN_s$SEED.json $R/RF4N_s$SEED.json $R/RF4C_s$SEED.json $R/RORNT_s$SEED.json >> $R/chain.log 2>&1; }
while kill -0 3520866 2>/dev/null; do sleep 15; done              # chain32's RF4N arm
log "RF4N ended (chain32's arm)"
py8 .venv/bin/python -m cam_live.eval.competence pair-check --inputs-only $R/RORN_s$SEED.json $R/RF4N_s$SEED.json --out $R/pair_R_s$SEED.json >> $R/chain.log 2>&1
log "pair-check R rc=$?"
score
# CAM's full loop on Ornith (qwen3_5 backbone path, LoRA option b, native proposer; full size, persistent learning)
OB="--set backbone.name=ornith-ai/Ornith-1.5-9B --set backbone.revision=489cb97981b8654bcfcf30ce1f94ed1b62e07b53 --set backbone.loader=qwen3_5 --set backbone.lora_targets=[\"q_proj\",\"v_proj\"] --set backbone.lora_targets_linear=[\"in_proj_qkv\"] --set agent.proposer_format=native --set nn.max_prompt_tokens=16384"
OX="$(cat $R/o_extra.flags 2>/dev/null)"
log "CAM-on-Ornith: configs/ornith_live.yaml of $(cat $S9/COMMIT)"
OPLAN="SW:rle,WEBFACT:0,MECH:7,CU:record_item,RESEARCH:1"
OCOM="--paired --seed $SEED --plan $OPLAN --decisions 8 --learn-budget-s 1e9 --lease-hold-s 840 --hold-s 30000 --objective-s 6000 --set agent.keep_prompts=true --root $R $AUTH"
wait_mem 25000
arm $S9 OC $ORNV -m cam_live.eval.competence run --arm C $OCOM --config $S9/cam_live/configs/ornith_live.yaml --arm-name OC --out $R/OC_s$SEED.json
prune $R/OC_s$SEED
wait_mem 25000
arm $S9 OBp $ORNV -m cam_live.eval.competence run --arm Bp $OCOM --config $S9/cam_live/configs/ornith_live.yaml --arm-name OBp --out $R/OBp_s$SEED.json
prune $R/OBp_s$SEED
env PYTHONPATH=$S9/cam_live/src .venv/bin/python -m cam_live.eval.competence pair-check --inputs-only $R/OBp_s$SEED.json $R/OC_s$SEED.json --out $R/pair_O_s$SEED.json >> $R/chain.log 2>&1
log "pair-check O rc=$?"
# Qwen3-4B B' pairs (question 3 and the information pair)
PLAN="MECH:7,CU:record_item,SW:rle,WEBFACT:0,PLANDOC:staging"
B="--arm Bp --paired --seed $SEED --plan $PLAN --decisions 8 --plan-decisions 12 --learn-budget-s 1e9 --lease-hold-s 840 --hold-s 12000 --objective-s 4000 --no-save --set agent.keep_prompts=true --root $R"
wait_mem 12000
arm $S9 BB0 .venv/bin/python -m cam_live.eval.competence run $B --arm-name BB0 --out $R/BB0_s$SEED.json
wait_mem 12000
arm $S9 BBN .venv/bin/python -m cam_live.eval.competence run $B --arm-name BBN --out $R/BBN_s$SEED.json --set agent.proposer_format=native --set nn.max_prompt_tokens=16384
wait_mem 12000
arm $S9 BBT .venv/bin/python -m cam_live.eval.competence run $B --arm-name BBT --out $R/BBT_s$SEED.json --set agent.proposer_page_text_chars=1500 --set agent.proposer_digest_exclude=metric --set agent.proposer_read_text_chars=4000
env PYTHONPATH=$S9/cam_live/src .venv/bin/python -m cam_live.eval.competence pair-check --inputs-only $R/BB0_s$SEED.json $R/BBN_s$SEED.json --out $R/pair_BB0_BBN_s$SEED.json >> $R/chain.log 2>&1
env PYTHONPATH=$S9/cam_live/src .venv/bin/python -m cam_live.eval.competence pair-check --inputs-only --strip "[page text],[metric]" $R/BB0_s$SEED.json $R/BBT_s$SEED.json --out $R/pair_BB0_BBT_s$SEED.json >> $R/chain.log 2>&1
log "pair-check BB rc=$?"
# the arm-A research series' last arm on its snapshot (11: research objectives keep the previous page, as RORN / RF4N)
wait_mem 10000
arm $CB/snapBB11 RF4C .venv/bin/python -m cam_live.eval.competence run $A --plan $RPLAN $RES --arm-name RF4C --out $R/RF4C_s$SEED.json --generator $Q4 --gen-format cam
py8 .venv/bin/python -m cam_live.eval.competence pair-check --inputs-only $R/RORN_s$SEED.json $R/RF4N_s$SEED.json $R/RF4C_s$SEED.json --out $R/pair_R_s$SEED.json >> $R/chain.log 2>&1
log "pair-check R rc=$?"
score
wait_mem 10000
arm $S8 NBN /workspace/camlive/.venv_nanbeige/bin/python -I $S/run_isolated.py $S8/cam_live/src run $A --plan $PLAN --decisions 8 --plan-decisions 12 \
  --arm-name NBN --out $R/NBN_s$SEED.json --gen-format native --gen-think 512 \
  --generator Nanbeige/Nanbeige4.2-3B@b82e54bd609793562a75cbf9337970a93369eab5 --gen-remote-code
log "chain34 done"
