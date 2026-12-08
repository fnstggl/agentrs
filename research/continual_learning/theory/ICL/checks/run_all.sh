#!/bin/bash
# Runs every ICL numeric check on the research CPU lane with at most 2 threads; prints all output.
# Usage: bash run_all.sh   (from theory/ICL/checks)
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY=/workspace/venvs/clr/bin/python
for f in c01_clr_icl.py c02_cmf_icl.py c03_layerwise_nullspace.py c04_noise_relaxation.py c05_conflict_test.py \
         c06_backfill.py c07_rl_icl.py c08_minimality.py c09_plasticity_expansion.py; do
  echo "### $f"
  start=$(date +%s)
  taskset -c 48,49 $PY "$f"
  echo "exit code: $?  (wall $(( $(date +%s) - start ))s)"
  echo
done
