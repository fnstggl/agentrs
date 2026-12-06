#!/bin/bash
source /workspace/crucible6-work/research/venv/craftax/bin/activate
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu
B=/workspace/crucible6-work/research/bench
R=$B/results_env.jsonl
run() { cores=$1; shift; XLA_FLAGS="$XF" taskset -c $cores python -I $B/bench_craftax_env.py "$@" 2>&1 | grep '^{' >> $R; }
XF="" run 24 Craftax-Classic-Symbolic-v1 64 200 none vmap &
XF="" run 25 Craftax-Classic-Symbolic-v1 64 200 optimistic vmap &
XF="" run 26 Craftax-Symbolic-v1 64 200 optimistic vmap &
XF="" run 27 Craftax-Symbolic-v1 64 200 none vmap &
XF="" run 28-35 Craftax-Classic-Symbolic-v1 1024 100 optimistic vmap &
XF="--xla_force_host_platform_device_count=8" run 36-43 Craftax-Classic-Symbolic-v1 1024 100 optimistic pmap &
XF="--xla_force_host_platform_device_count=8" run 44-51 Craftax-Symbolic-v1 1024 100 optimistic pmap &
wait
