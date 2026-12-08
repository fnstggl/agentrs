#!/bin/bash
# REHAB-B second runner (CPU 101): amendment conditions and B6; then helps with B2 dense (cell locks prevent overlap).
cd "$(dirname "$0")/../../.." || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src
CPU=${REHAB_B_CPU:-101}
PY=/workspace/venvs/clr/bin/python
run() { echo "=== $(date -u +%FT%TZ) $*"; taskset -c $CPU $PY "$@"; echo "=== rc=$? $(date -u +%FT%TZ)"; }
run cam_rehab/B/scripts/exp_b4_lineage.py --seeds 0 1 2 --conditions aggressive
run cam_rehab/B/scripts/exp_b6_a_census.py --seeds 0 1
run cam_rehab/B/scripts/exp_b2_evidence.py --regime dense --strategies cam gate_info scale_lr_info sgd --seeds 0 1 2 3 4
echo "EXTRA_DONE $(date -u +%FT%TZ)"
