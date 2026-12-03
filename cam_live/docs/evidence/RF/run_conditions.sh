#!/bin/bash
# RF conditions with the responsive learner (debug scale, CPU, 1 thread per process, cores 24-111, nice 10):
# flip (the predictive metric changes at decision 300) and reach (another objective, same consequences).
set -u
cd "$(dirname "$0")/../../../.."
export PYTHONPATH=cam_live/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
PY=/workspace/agentrs/.venv_ornith/bin/python
OUT=cam_live/docs/evidence/RF
run() { taskset -c 24-111 nice -n 10 $PY -m cam_live.eval.feedbacklab --learner responsive --decisions 600 \
          --seeds 0 1 2 3 --log-every 100 "$@"; }
run --arms current fixed --flip-at-decision 300 --out $OUT/flip600_a.json > $OUT/flip600_a.log 2>&1 &
run --arms learned learned_forced --flip-at-decision 300 --out $OUT/flip600_b.json > $OUT/flip600_b.log 2>&1 &
run --arms current fixed learned learned_forced --objective reach --out $OUT/reach600.json > $OUT/reach600.log 2>&1 &
wait
