#!/bin/bash
# Second resumable queue for check B (byte-matched ridge, 4 MiB budget, REX-C false-spawn controls). CPU 54.
cd /workspace/agentrs-wt-clr/research/continual_learning
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPYCACHEPREFIX=/tmp/claude-0/clr-pycache-synsimple; unset PYTHONDONTWRITEBYTECODE
PY="taskset -c 54 /workspace/venvs/clr/bin/python reviews/R3/SYN-SIMPLE/checks/check_b_eb.py"
while read -r fam pre arm budget; do
  [ -z "$fam" ] && continue
  echo "=== $(date -u +%H:%M:%S) $fam $pre $arm $budget"
  timeout 1800 $PY $fam $pre $arm $budget
done <<'JOBS'
E-B3 calib ridge 1048576
E-B4 calib ridge 1048576
E-B7 calib ridge 1048576
E-B7 calib replay 1048576
E-B8 h1000 ridge 1048576
E-B12 calib rex0 4194304
E-B12 calib replay 4194304
E-B12 calib replay 262144
E-B12 calib replay 65536
E-B3 calib rexc 1048576
E-B8 h1000 rexc 1048576
JOBS
echo "QUEUE_DONE $(date -u +%H:%M:%S)"
