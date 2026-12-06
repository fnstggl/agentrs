#!/bin/bash
# runpy.sh <worktree-crucible-dir> <outfile> <script> : run a probe script with the baseline env (fresh cache)
D=$1; O=$2; S=$3
W=/workspace/crucible6-work/tmp-a
. /workspace/agentrs-wt-c6/crucible6/docs/env/env.sh; export CRUCIBLE_CPUS=80-111
C=$(mktemp -d $W/cache-py.XXXX)
export PROBE_FAM=${PROBE_FAM:-} TMPDIR=$W/tmp CRUCIBLE_CACHE=$C CRUCIBLE_SEALED_DIR=$W/sealed CRUCIBLE_SLOTS_DIR=$W/slots
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$D" && taskset -c 80-111 python -I -c "import sys; sys.path.insert(0,'src'); exec(open('$S').read())" > "$O" 2>&1
