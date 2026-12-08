#!/bin/bash
# Sequential, resumable queue for check B (CPU 54, 1 thread). Log: checks/out_b/queue.log
cd /workspace/agentrs-wt-clr/research/continual_learning
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPYCACHEPREFIX=/tmp/claude-0/clr-pycache-synsimple; unset PYTHONDONTWRITEBYTECODE
PY="taskset -c 54 /workspace/venvs/clr/bin/python reviews/R3/SYN-SIMPLE/checks/check_b_eb.py"
while read -r fam pre arm budget; do
  [ -z "$fam" ] && continue
  echo "=== $(date -u +%H:%M:%S) $fam $pre $arm $budget"
  timeout 1800 $PY $fam $pre $arm $budget
done <<'JOBS'
E-B3 calib rex0 1048576
E-B3 calib replay 1048576
E-B4 calib rex0 1048576
E-B4 calib replay 1048576
E-B6 calib rexc 1048576
E-B6 calib rex0 1048576
E-B6 calib replay 1048576
E-B8 h1000 rex0 1048576
E-B8 h1000 replay 1048576
E-B5 history rex0 1048576
E-B5 history rexc 1048576
E-B4 calib rex0_v0 1048576
E-B4 calib rexc 1048576
E-B12 calib rex0 65536
E-B12 calib rex0 262144
E-B7 calib rex0 1048576
E-B9 calib rex0 1048576
E-B6 sparse rexc 1048576
JOBS
echo "QUEUE_DONE $(date -u +%H:%M:%S)"
