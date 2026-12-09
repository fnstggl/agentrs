#!/bin/bash
# IMPL-A smoke queue (dev seed 0; resumable: finished cells are skipped by smoke.py). Lane: $1 = CPU, $2 = chain.
cd /workspace/agentrs-wt-clr/research/continual_learning
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=/workspace/venvs/clr/bin/python
V=src/clr/candidates/vcen/smoke_out
R=src/clr/candidates/rex/smoke_out
run() { taskset -c $CPU $PY -m clr.candidates.vcen.smoke "$@" || echo "FAILED $*"; }
CPU=$1
if [ "$2" = "a" ]; then
  run $V clr.candidates.vcen:build_v1 E-B6 0 '{"query_mode": "stream", "D_rf": 128, "b0": 0.01}'
  run $V clr.candidates.vcen:build_v0p E-B6 0 '{"D_rf": 128, "b0": 0.01}'
  run $V clr.candidates.vcen:build_v1 E-B4 0 '{"D_rf": 128, "b0": 0.01}'
  run $V clr.candidates.vcen:build_v0p E-B4 0 '{"D_rf": 128, "b0": 0.01}'
else
  run $R clr.candidates.rex:build_rex0 E-B4 0 '{}'
  run $R clr.candidates.rex:build_rex0_design E-B4 0 '{}'
  run $R clr.candidates.rex:build_rexc E-B6 0 '{}'
  run $R clr.candidates.rex:build_rexc_design E-B6 0 '{}'
fi
echo QUEUE_DONE
