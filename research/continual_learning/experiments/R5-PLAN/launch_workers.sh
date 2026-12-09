#!/bin/bash
# Launch the 4 EVAL-P5 workers (CPUs 48, 51, 52, 54). Sealed dir and cache come from the caller's environment:
#   CLR_SEALED_DIR=<dir outside the repository> CLR_LEARNER_PYCACHE_PREFIX=<read-only cache> bash launch_workers.sh
cd "$(dirname "$0")/../.."
ORDER=$(cat experiments/R5-PLAN/ORDER.txt)
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
: "${CLR_SEALED_DIR:?set CLR_SEALED_DIR}"
k=0
for cpu in 48 51 52 54; do
  nohup taskset -c $cpu /workspace/venvs/clr/bin/python experiments/R5-PLAN/drive.py work --worker $k $ORDER \
    >> experiments/R5-PLAN/logs/worker$k.log 2>&1 &
  echo "worker $k cpu $cpu pid $!"
  k=$((k+1))
done
