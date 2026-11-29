#!/bin/bash
# EU section 10: paired A/B of the slow-step guard rule on LA's workshop (Cr2: calibrated_residual + interactions +
# per-run audits + the consequence head with refresh), world / seed 1, 6 objectives x 15 decisions, rate limits;
# snapshot snapG = LA's snapshot 10b + the calibrated-guard hunk of 194ed57a. Arms: GL (slow_guard_rule legacy) and
# GC (calibrated, m = 1e-3), paired at decision 0; then both arms' final adapters scored on the fixed Cr2-state prompts
# (world 1) and the other families' prompts (eu_interf_score.py). Starts when $E/guard_ab/GO exists (after the live
# run ends; the coordinator's go). One arm at a time; each arm holds the shared lease <= 840 s at a time.
E=/workspace/camlive/runs/cam_live/eu
R=$E/guard_ab
mkdir -p $R
until [ -e $R/GO ]; do sleep 30; done
SP=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/eu
cd /workspace/camlive
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock CAM_LIVE_HOME=$E/ornith/home OMP_NUM_THREADS=4 \
  PYTHONHASHSEED=0 HF_HOME=/workspace/.hf_home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH=$SP/snapG/cam_live/src CAM_LIVE_EVAL_COMMIT=EU-snapG
wait_mem() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$1" ]; do sleep 30; done; }
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/chain.log; }
CQ="--set consequence.enabled=true --set consequence.exec_source=true --set consequence.record_cut=3 --set consequence.refresh_steps=4 --set consequence.refresh_lr=0.001 --set consequence.refresh_retain=0.5"
L2="--set agent.selection_rule=calibrated_residual --set la.interactions=true"
C="--seed 1 --world-seed 1 --objectives 6 --decisions 15 --audit-every 1 --cooldown-s 150 --root $R --lease-hold-s 840 --save $CQ $L2"
for arm in GL:legacy GC:calibrated; do
  A=${arm%%:*}; RULE=${arm#*:}
  # one resident workshop arm at a time (LA's chain arms included): wait until no other one is running
  while pgrep -f "cam_live.eval.workshop run" > /dev/null; do sleep 30; done
  wait_mem 12000; log "start $A ($RULE)"
  nice -n 10 .venv/bin/python -m cam_live.eval.workshop run --arm $A $C --out $R/$A.json \
    --set "credit.learner.slow_guard_rule=\"$RULE\"" >> $R/$A.log 2>&1
  log "end $A rc=$?"
done
.venv/bin/python -c "import json,sys; from cam_live.eval.competence import pair_check; print(json.dumps(pair_check(sys.argv[1:], inputs_only=True), default=str)[:3000])" \
  $R/GL.json $R/GC.json > $R/pair_check.json 2>&1
# the adapters each arm ended with, on the fixed prompts (one Qwen3-4B under the lock; resumable)
unset PYTHONPATH
V=""
for A in GL GC; do W=$R/${A}_s1/agent_checkpoint/weights; V="$V $A=$W/semantic_adapters.safetensors,$W/buffers.safetensors"; done
for k in 1 2 3; do .venv/bin/python $E/scripts/eu_interf_score.py $R/score_cr2.json $E/interf2/cap_cr2.pkl $V >> $R/score.log 2>&1; done
for k in 1 2 3; do .venv/bin/python $E/scripts/eu_interf_score.py $R/score_other.json $E/interf/cap_ws.pkl,$E/interf/cap_comp.pkl $V >> $R/score.log 2>&1; done
cd $E && EU_WORLD=1 /workspace/camlive/.venv/bin/python scripts/eu_interf_report.py guard_ab/score_cr2.json > guard_ab/report_cr2.md 2>/dev/null
EU_WORLD=0 /workspace/camlive/.venv/bin/python scripts/eu_interf_report.py guard_ab/score_other.json > guard_ab/report_other.md 2>/dev/null
/workspace/camlive/.venv/bin/python scripts/eu_guard_scan.py guard_ab/scan.json $R > guard_ab/scan.log 2>&1
log done
