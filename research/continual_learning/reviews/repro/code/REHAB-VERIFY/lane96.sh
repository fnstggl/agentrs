#!/bin/bash
# REHAB-VERIFY lane CPU 96: REHAB-B builder-code reruns with fresh seeds (outputs redirected by run_b.py), then helps
# with the A4 queue (cells are claimed by lock files, so the two lanes never run the same cell).
cd /workspace/agentrs-wt-clr/research/continual_learning || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src
PY=/workspace/venvs/clr/bin/python
V=reviews/repro/code/REHAB-VERIFY
OB=$V/out/B
B=cam_rehab/B/scripts
run() { echo "=== $(date -u +%FT%TZ) $*"; taskset -c 96 $PY "$@"; echo "=== rc=$? $(date -u +%FT%TZ)"; }
run $V/run_b.py $OB $B/exp_b1_operator.py --seeds 3 4 5 --block 32
run $V/run_b.py $OB $B/exp_b2_evidence.py --regime sparse --strategies cam gate_info gate_gradnorm --seeds 5 6 7
run $V/run_b.py $OB $B/exp_b4_lineage.py --seeds 3 4 5
run $V/run_b.py $OB $B/exp_b4_lineage.py --seeds 3 4 5 --conditions aggressive
run $V/run_b.py $OB $B/exp_b5_fresh.py --seeds 3 4 5
export CAMREHAB_CPU=96 CAMREHAB_RESULTS=$PWD/$V/out/A
unset PYTHONPATH
run cam_rehab/A/scripts/a4_ablation.py --seeds 3,4,5 --cells full,remove:trunk,freeze:trunk,freeze:core_blocks,remove:core_blocks,freeze:tokenizer,freeze:feature_map,remove:world,remove:transition,remove:fast_prior
echo "LANE96_DONE $(date -u +%FT%TZ)"
