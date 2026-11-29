#!/bin/bash
# EU section 10: score LA's paired guard arms (chain18: Cr2sl = legacy, Cr2sc = calibrated m = 1e-3; world 0,
# seed 0, snapshot 11) - the final adapters of both on fixed prompts, plus their slow steps from the learner logs.
#   1. capture 24 world-0 Cr2-state prior inputs: an agent warm-started from the LEGACY arm's final checkpoint,
#      learning off, Cr2's settings, world 0 (the same prompts then score both arms)
#   2. eu_interf_score.py: base vs each arm's LoRA / bridge / both (+ the initial core's belief) on the world-0 prompts
#      and on the 41 other-family prompts; eu_interf_report.py (world-0 mechanics for prior quality)
#   3. eu_guard_scan.py / eu_guard_analyse.py over both runs' learner logs (applied / reverted, veto terms)
# usage: chain_guard_score.sh RUN_DIR_LEGACY RUN_DIR_CALIBRATED   (each contains agent_checkpoint/ and agent/learner/)
# One big model at a time (the capture and the scorer each take the shared lock).
set -u
RL=$1; RC=$2
E=/workspace/camlive/runs/cam_live/eu
R=$E/guard_la
mkdir -p $R
cd /workspace/camlive
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock CAM_LIVE_HOME=$E/ornith/home OMP_NUM_THREADS=4 \
  PYTHONHASHSEED=0 HF_HOME=/workspace/.hf_home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/chain.log; }
CQ="--set consequence.enabled=true --set consequence.exec_source=true --set consequence.record_cut=3 --set consequence.refresh_steps=4 --set consequence.refresh_lr=0.001 --set consequence.refresh_retain=0.5"
L2="--set agent.selection_rule=calibrated_residual --set la.interactions=true"
while pgrep -f "cam_live.eval.workshop run" > /dev/null; do sleep 30; done      # one resident workshop arm at a time
log "capture (world 0, from $RL)"
rm -f $R/cap_w0.pkl
EU_CAPTURE=$R/cap_w0.pkl .venv/bin/python $E/scripts/eu_interf_capture2.py workshop run --arm CAPW0 --base Bp --seed 0 \
  --world-seed 0 --objectives 3 --decisions 8 --cooldown-s 150 --audit-every 1 --root $R --out $R/CAPW0.json \
  --init-from $RL/agent_checkpoint --init-mode weights $CQ $L2 --set agent.learning=false > $R/CAPW0.log 2>&1
log "capture rc=$?"
rm -rf $R/CAPW0_s0/obj*/checkpoints $R/CAPW0_s0/agent/learner/promoted
V=""
for A in L:$RL C:$RC; do T=${A%%:*}; W=${A#*:}/agent_checkpoint/weights; V="$V $T=$W/semantic_adapters.safetensors,$W/buffers.safetensors"; done
for k in 1 2 3; do .venv/bin/python $E/scripts/eu_interf_score.py $R/score_w0.json $R/cap_w0.pkl $V >> $R/score.log 2>&1; done
for k in 1 2 3; do .venv/bin/python $E/scripts/eu_interf_score.py $R/score_other.json $E/interf/cap_ws.pkl,$E/interf/cap_comp.pkl $V >> $R/score.log 2>&1; done
cd $E
EU_WORLD=0 /workspace/camlive/.venv/bin/python scripts/eu_interf_report.py guard_la/score_w0.json > guard_la/report_w0.md 2> guard_la/report_w0.json
EU_WORLD=0 /workspace/camlive/.venv/bin/python scripts/eu_interf_report.py guard_la/score_other.json > guard_la/report_other.md 2> guard_la/report_other.json
/workspace/camlive/.venv/bin/python scripts/eu_guard_scan.py guard_la/scan.json $RL $RC > guard_la/scan.log 2>&1
/workspace/camlive/.venv/bin/python -c "import json; json.dump({}, open('guard_la/bk.json','w'))"
/workspace/camlive/.venv/bin/python scripts/eu_guard_analyse.py guard_la/scan.json guard_la/bk.json guard_la/analysis.json > guard_la/analysis.log 2>&1
log done
