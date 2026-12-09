#!/bin/bash
# Launch EVAL-P5 workers, one per CPU of the lane. Sealed dir and cache come from the caller's environment:
#   CLR_SEALED_DIR=<dir outside the repository> CLR_LEARNER_PYCACHE_PREFIX=<read-only cache> \
#     [CPUS="48 51 52 54"] [FIRST_ID=0] bash launch_workers.sh
# Lane (coordinator, 2026-12-09 ~01:45 UTC): 48 49 50 51 52 54 55 97 98 99 (<= 10 processes, 1 thread each).
cd "$(dirname "$0")/../.."
ORDER=$(cat experiments/R5-PLAN/ORDER.txt)
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
: "${CLR_SEALED_DIR:?set CLR_SEALED_DIR}"
CPUS=${CPUS:-"48 51 52 54 49 50 55 97 98 99"}
k=${FIRST_ID:-0}
for cpu in $CPUS; do
  nohup taskset -c $cpu /workspace/venvs/clr/bin/python experiments/R5-PLAN/drive.py work --worker $k $ORDER \
    >> experiments/R5-PLAN/logs/worker$k.log 2>&1 &
  echo "worker $k cpu $cpu pid $!"
  k=$((k+1))
done
