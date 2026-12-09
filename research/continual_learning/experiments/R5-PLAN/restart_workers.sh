#!/bin/bash
# Graceful restart of the EVAL-P5 workers: they exit between cells (STOP file), then 4 new workers load the current
# code. Needs CLR_SEALED_DIR and CLR_LEARNER_PYCACHE_PREFIX in the caller's environment (never written here).
# Run pinned to one of the lane's CPUs:  taskset -c 54 bash experiments/R5-PLAN/restart_workers.sh
cd "$(dirname "$0")/../.."
: "${CLR_SEALED_DIR:?set CLR_SEALED_DIR}"
touch experiments/R5-PLAN/STOP
until [ "$(pgrep -f 'bin/python experiments/R5-PLAN/drive.py work' | wc -l)" -eq 0 ]; do sleep 5; done
rm -f experiments/R5-PLAN/STOP
bash experiments/R5-PLAN/launch_workers.sh
