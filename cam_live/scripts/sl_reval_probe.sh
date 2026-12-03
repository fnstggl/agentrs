#!/bin/bash
# LCL re-validation (2026-12-03): the generation probe (scripts/lcl_generation_probe.py, evidence
# docs/evidence/LCL/generation_probe_w0.json) again, with the original learning run's REAL final weights. The original
# "trained" arm (probe_E*) loaded learn_L/agent_checkpoint = the weights after the first of 8 objectives. Same code as
# the original probe (c4e076bd8; its cam_live/src equals e66b87cbd's), same seeds, one process per seed as originally
# (probe_E = seed 0, probe_E_s1, probe_E_s2).
#   sl_reval_probe.sh GPU [CHECKPOINT NAME EXPECTED_DECISIONS]
set -u
GPU=$1
CK=${2:-/workspace/agentrs/runs/cam_live/sl/main/w0/learn_L/obj07/checkpoints/ckpt_00000002}
NAME=${3:-E8}; WANT=${4:-107}
REPO=/workspace/agentrs
OLD=${SL_PROBE_CODE:-/workspace/agentrs-wt-lclreval-c4e}
OUT=${SL_REVAL_ROOT:-/workspace/agentrs-lclreval-runs}/e66/probe
PY=$REPO/.venv_ornith/bin/python
mkdir -p "$OUT"
got=$($PY -c "import json,re,sys; print(re.search(r'decisions=(\d+)', json.load(open(sys.argv[1]+'/MANIFEST.json'))['notes']).group(1))" "$CK")
[ "$got" = "$WANT" ] || { echo "start $CK holds decisions=$got, expected $WANT" >&2; exit 5; }
procs=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader | wc -l)
[ "$procs" -eq 0 ] || { echo "GPU $GPU busy" >&2; exit 3; }
for s in 0 1 2; do
  n=$NAME; [ "$s" = 0 ] || n=${NAME}_s$s
  CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 HF_HOME=/workspace/agentrs-cache/hf_home CAM_LIVE_HOME=$REPO/runs/cam_live \
  PYTHONHASHSEED=0 PYTHONPATH=$OLD/cam_live/src \
  $PY "$OLD/cam_live/scripts/lcl_generation_probe.py" --weights "$CK" --name "$n" --out "$OUT/probe_$n.json" \
      --world 0 --seeds "$s" >> "$OUT/probe_$n.log" 2>&1
  echo "$(date -u +%FT%TZ) probe $n rc=$?"
  for c in "$OUT/probe_$n"/s*/o*/checkpoints/ckpt_* "$OUT/probe_$n"/s*/agent/checkpoints/ckpt_*; do
    [ -d "$c" ] && find "$c" -mindepth 1 -maxdepth 1 ! -name MANIFEST.json -exec rm -rf {} +
  done
done
