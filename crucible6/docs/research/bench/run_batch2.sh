#!/bin/bash
source /workspace/crucible6-work/research/venv/craftax/bin/activate
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu
B=/workspace/crucible6-work/research/bench
R=$B/results_ppo.jsonl
run() { cores=$1; shift; taskset -c $cores python -I $B/bench_ppo_rnn.py "$@" 2>&1 | grep '^{\|Error' >> $R; }
run 24 Craftax-Classic-Symbolic-v1 64 5 512 &
run 25 Craftax-Classic-Symbolic-v1 64 5 128 &
run 28-35 Craftax-Classic-Symbolic-v1 256 5 512 &
run 36-43 Craftax-Classic-Symbolic-v1 1024 3 512 &
wait
