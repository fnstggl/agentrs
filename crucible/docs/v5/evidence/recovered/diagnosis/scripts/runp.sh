#!/bin/bash
# runp.sh <worktree-crucible-dir> <outfile> <cache-dir> : run probe_rec1.py with the baseline env
D=$1; O=$2; C=$3
W=/workspace/crucible6-work/tmp-a
. /workspace/agentrs-wt-c6/crucible6/docs/env/env.sh; export CRUCIBLE_CPUS=80-111
mkdir -p "$C"
export TMPDIR=$W/tmp CRUCIBLE_CACHE=$C CRUCIBLE_SEALED_DIR=$W/sealed CRUCIBLE_SLOTS_DIR=$W/slots
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src
cd "$D" && taskset -c ${RUNT_CPUS:-80-111} python -I -c "import sys; sys.path.insert(0,'src'); exec(open('$W/probe_rec1.py').read())" > "$O" 2>&1
