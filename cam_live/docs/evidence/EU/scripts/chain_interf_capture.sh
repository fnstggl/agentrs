#!/bin/bash
# EU adapter interference: capture fixed prior inputs (prompt, candidate pieces, b) from an agent warm-started from
# attempt 4's weights (ckpt_00000095 = attempt-4 adapters + core), learning off, in-family (PLAN staging) and out of
# family (workshop HMX, MECH, SW, WEBFACT). One GPU process; the harnesses hold the shared lease <= 840 s at a time.
cd /workspace/camlive
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONHASHSEED=0 OMP_NUM_THREADS=4
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock HF_HOME=/workspace/.hf_home
E=/workspace/camlive/runs/cam_live/eu
R=$E/interf
mkdir -p $R
CK=$E/experienced/ckpt_00000095
PY=/workspace/camlive/.venv/bin/python
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/chain.log; }
log start
EU_CAPTURE=$R/cap_ws.pkl $PY $E/scripts/eu_interf_capture.py workshop run --arm CAPW --base Bp --seed 0 --world-seed 0 \
  --objectives 2 --decisions 8 --cooldown-s 150 --root $R --out $R/CAPW.json --init-from $CK --init-mode weights \
  --set agent.learning=false > $R/CAPW.log 2>&1
log "workshop rc=$?"
EU_CAPTURE=$R/cap_comp.pkl $PY $E/scripts/eu_interf_capture.py competence run --arm Bp --arm-name CAPC --seed 0 \
  --plan PLAN:staging,MECH:7,SW:rle,WEBFACT:0 --decisions 8 --plan-decisions 8 --root $R --out $R/CAPC.json \
  --lease-hold-s 840 --hold-s 5400 --objective-s 900 --port-base 19480 --no-save --init-from $CK --init-mode weights \
  --set agent.learning=false > $R/CAPC.log 2>&1
log "competence rc=$?"
log done
