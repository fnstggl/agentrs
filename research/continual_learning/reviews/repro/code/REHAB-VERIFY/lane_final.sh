#!/bin/bash
# REHAB-VERIFY final lane (run after lane53/lane96 finish): independent measurements that need compute.
# usage: lane_final.sh <cpu>
cd /workspace/agentrs-wt-clr/research/continual_learning/reviews/repro/code/REHAB-VERIFY || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=../../../../src
PY=/workspace/venvs/clr/bin/python
C=${1:-96}
run() { echo "=== $(date -u +%FT%TZ) $*"; taskset -c $C $PY "$@"; echo "=== rc=$? $(date -u +%FT%TZ)"; }
case "$2" in
  b1) run indep_b1.py out/indep_b1.json equal 3
      run indep_b1.py out/indep_b1.json stress 3 ;;
  misc) run leak_a.py out/leak_a.json
      : # indep_b5 already run on all seeds (out/indep_b5)
      :
esac
echo "FINAL_$2_DONE $(date -u +%FT%TZ)"
