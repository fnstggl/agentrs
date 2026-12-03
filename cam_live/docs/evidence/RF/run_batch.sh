#!/bin/bash
# FeedbackLab arms (debug scale, CPU, 1 thread per process, cores 24-111).
# Usage: [LEARNER=agent|responsive] [FLIP_DEC=n] [ARMGROUPS="a b;c d"] run_batch.sh <tag> <decisions> <flip_days> <objective> <seeds...>
set -u
TAG=$1; N=$2; FLIP=$3; OBJ=$4; shift 4; SEEDS="$@"
cd "$(dirname "$0")/../../../.."
export PYTHONPATH=cam_live/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
PY=/workspace/agentrs/.venv_ornith/bin/python
OUT=cam_live/docs/evidence/RF
IFS=';' read -ra GL <<< "${ARMGROUPS:-current observe;fixed frozen;learned learned_forced}"
for GROUP in "${GL[@]}"; do
  G=${GROUP// /_}
  taskset -c 24-111 nice -n 10 $PY -m cam_live.eval.feedbacklab --arms $GROUP --seeds $SEEDS --decisions $N \
     --flip-at-days $FLIP --objective $OBJ --learner ${LEARNER:-agent} --flip-at-decision ${FLIP_DEC:-0} --log-every 100 --out $OUT/${TAG}_${G}.json > $OUT/${TAG}_${G}.log 2>&1 &
done
wait
