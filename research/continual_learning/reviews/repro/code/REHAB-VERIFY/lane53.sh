#!/bin/bash
# REHAB-VERIFY lane CPU 53: REHAB-A builder-code reruns with fresh seeds (subprocess transport as the builder:
# evaluator parent + spawned learner child, both pinned to CPU 53; they alternate, never both busy).
cd /workspace/agentrs-wt-clr/research/continual_learning || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CAMREHAB_CPU=53 CAMREHAB_RESULTS=$PWD/reviews/repro/code/REHAB-VERIFY/out/A
PY=/workspace/venvs/clr/bin/python
S=cam_rehab/A/scripts
run() { echo "=== $(date -u +%FT%TZ) $*"; taskset -c 53 $PY "$@"; echo "=== rc=$? $(date -u +%FT%TZ)"; }
run $S/a1_lifetime.py --seeds 3,4,5 --arms sparse
run $S/a2_usefulness.py --seeds 5,6,7,8,9
run $S/a1_lifetime.py --seeds 3,4 --arms informative
run $S/a4_ablation.py --seeds 3,4,5 --cells full,remove:trunk,freeze:trunk,freeze:core_blocks,remove:core_blocks,freeze:tokenizer,freeze:feature_map,remove:world,remove:transition,remove:fast_prior
echo "LANE53_DONE $(date -u +%FT%TZ)"
