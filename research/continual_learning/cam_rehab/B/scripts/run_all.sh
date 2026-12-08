#!/bin/bash
# REHAB-B: all registered experiments, sequential on one CPU (resumable: finished cells are skipped).
cd "$(dirname "$0")/../../.." || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src
CPU=${REHAB_B_CPU:-103}
PY=/workspace/venvs/clr/bin/python
run() { echo "=== $(date -u +%FT%TZ) $*"; taskset -c $CPU $PY "$@"; echo "=== rc=$? $(date -u +%FT%TZ)"; }
run cam_rehab/B/scripts/exp_b1_operator.py --seeds 0 1 2 --block 32
run cam_rehab/B/scripts/exp_b4_lineage.py --seeds 0 1 2
run cam_rehab/B/scripts/exp_b5_fresh.py --seeds 0 1 2
run cam_rehab/B/scripts/exp_b3_analytic.py --seeds 0 1 2 3 4 --runs 5 --block 64
run cam_rehab/B/scripts/exp_b2_evidence.py --regime sparse --seeds 0 1 2 3 4
run cam_rehab/B/scripts/exp_b2_evidence.py --regime dense --strategies cam gate_info scale_lr_info sgd --seeds 0 1 2 3 4
echo "ALL_DONE $(date -u +%FT%TZ)"
