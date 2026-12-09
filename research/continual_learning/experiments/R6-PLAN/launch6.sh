#!/bin/bash
# Launch R6-CONFIRM workers, one per CPU of the lane (<= 4 processes, 1 thread each). The sealed directory and the
# read-only learner cache come from the caller's environment (never written into a repository file):
#   CLR_SEALED_DIR=<dir outside the repository> CLR_LEARNER_PYCACHE_PREFIX=/tmp/clr-pycache-r6 \
#     [CPUS="48 49 50 51"] [FIRST_ID=0] bash experiments/R6-PLAN/launch6.sh
cd "$(dirname "$0")/../.."
ORDER=$(cat experiments/R6-PLAN/ORDER.txt)
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
: "${CLR_SEALED_DIR:?set CLR_SEALED_DIR}"
CPUS=${CPUS:-"48 49 50 51"}
k=${FIRST_ID:-0}
for cpu in $CPUS; do
  nohup taskset -c $cpu /workspace/venvs/clr/bin/python experiments/R6-PLAN/drive6.py work --worker $k $ORDER \
    >> experiments/R6-PLAN/logs/worker$k.log 2>&1 &
  echo "worker $k cpu $cpu pid $! $(date -u +%H:%M:%S)" | tee -a experiments/R6-PLAN/logs/pids.log
  k=$((k+1))
done
