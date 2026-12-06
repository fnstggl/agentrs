#!/bin/bash
set -u
cd /workspace/crucible6-work/tmp-r/crucible6
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu PYTHONPATH=/workspace/crucible6-work/tmp-r/crucible6/src
PY=/workspace/venvs/crucible/bin/python
D=/workspace/crucible6-work/tmp-r-data/rerun
S=/tmp/claude-0/-workspace/041b8c6f-3695-4bfb-8274-cb7d9bd54777/scratchpad/rerun.py
for id in E6 E2 E10 E12; do
  echo "=== $id $(date +%T)"; rm -rf $D/$id
  taskset -c 96-103 $PY $S $id $D/$id > $D/$id.log 2>&1; echo "exit $? $(date +%T)"
done
echo "=== E1 $(date +%T)"; rm -rf $D/E1
WITH_LONG=1 taskset -c 96-103 $PY $S E1 $D/E1 > $D/E1.log 2>&1; echo "exit $? $(date +%T)"
