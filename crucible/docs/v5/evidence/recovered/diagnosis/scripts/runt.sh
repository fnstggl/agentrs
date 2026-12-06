#!/bin/bash
# runt.sh <worktree-crucible-dir> <outfile> <pytest args...>  -- same env as run_baseline.sh, serial
D=$1; O=$2; shift 2
W=/workspace/crucible6-work/tmp-a
. /workspace/agentrs-wt-c6/crucible6/docs/env/env.sh; export CRUCIBLE_CPUS=80-111
export TMPDIR=${RUNT_TMPDIR:-$W/tmp} CRUCIBLE_CACHE=${RUNT_CACHE:-$W/cache} CRUCIBLE_SEALED_DIR=$W/sealed CRUCIBLE_LOCKED_LOG=$W/sealed/locked_test_access.jsonl CRUCIBLE_SLOTS_DIR=$W/slots
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu CRUCIBLE_ENCODER_DEVICE=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src${RUNT_PP:+:$RUNT_PP}
cd "$D" && taskset -c ${RUNT_CPUS:-80-111} python -m pytest -p no:cacheprovider -q -rfE --timeout ${RUNT_TIMEOUT:-900} "$@" > "$O" 2>&1
echo "exit $?" >> "$O"
