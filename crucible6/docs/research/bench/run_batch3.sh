#!/bin/bash
source /workspace/crucible6-work/research/venv/craftax/bin/activate
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu
B=/workspace/crucible6-work/research/bench
XLA_FLAGS=--xla_force_host_platform_device_count=32 taskset -c 24-55 python -I $B/bench_craftax_env.py Craftax-Classic-Symbolic-v1 4096 100 optimistic pmap 2>&1 | grep '^{' >> $B/results_env.jsonl
XLA_FLAGS=--xla_force_host_platform_device_count=8 taskset -c 24-31 python -I $B/bench_ppo_pop.py 64 5 128 2>&1 | grep '^{\|Error' >> $B/results_ppo.jsonl
