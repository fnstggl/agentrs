#!/bin/bash
# EL L2 development scoring, one wave of parallel workers (2 CPUs each) on 40-55 (DEVELOPMENT DATA ONLY).
#   bash score_wave.sh OUT WAVE        WAVE = 1 (gate) | 2 (reported)
set -u
OUT=$1; WAVE=$2
cd "$(dirname "$0")/../../.."
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu PYTHONPATH=src:scripts
PY=/workspace/venvs/crucible/bin/python
DRV=evidence/raw/L2-EL-dev-20261208/dev_score.py
w() { local TAG=$1 CPUS=$2; shift 2; taskset -c "$CPUS" $PY -u $DRV worker "$OUT" "$TAG" "$CPUS" "$@" > "$OUT.$TAG.log" 2>&1 & }
mkdir -p "$(dirname "$OUT")"
if [ "$WAVE" = 1a ]; then              # 40-47 (free once A6 has finished)
  w w1a 40-41 --base --p A1 --i A1
  w w1b 42-43 --p A2 --i A2
  w w1c 44-45 --p A3 --i A3
  w w1d 46-47 --p A4 --i A4
elif [ "$WAVE" = 1b ]; then            # 48-55 (free once A7 has finished)
  w w1e 48-49 --p frozen_s0 --i random wait
  w w1f 50-51 --p frozen_s1 --i frozen_s0
  w w1g 52-53 --p A1@400 --i A5
  w w1h 54-55 --p A7@400 --i A6
elif [ "$WAVE" = 2a ]; then            # reported, 40-47
  w w2a 40-41 --p A6 --i frozen_s1
  w w2b 42-43 --p A3@stage1 --i A3@stage1
  w w2c 44-45 --p A4@stage1 --i A4@stage1
  w w2d 46-47 --p A2@400 --i A1@400
elif [ "$WAVE" = 2b ]; then            # reported, 48-55
  w w2e 48-49 --p A3@400 --i A2@400
  w w2f 50-51 --p A4@400 --i A3@400
  w w2g 52-53 --i A4@400
fi
wait
echo "wave $WAVE done"
