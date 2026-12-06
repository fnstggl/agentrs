#!/bin/bash
source /workspace/crucible6-work/research/venv/craftax/bin/activate
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu
B=/workspace/crucible6-work/research/bench; R=$B/results_lattice.jsonl
run() { cores=$1; shift; XLA_FLAGS="$XF" taskset -c $cores python -I $B/bench_chunk_lattice.py "$@" 2>&1 | grep '^{' >> $R; }
XF="" run 24 table 64 16 100 vmap &
XF="" run 25 switch 64 16 100 vmap &
XF="" run 26 table 16 64 100 vmap &
XF="--xla_force_host_platform_device_count=8" run 28-35 table 512 16 100 pmap &
XF="--xla_force_host_platform_device_count=8" run 36-43 switch 512 16 100 pmap &
wait
