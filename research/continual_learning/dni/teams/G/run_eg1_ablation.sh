#!/bin/bash
# E-G1 ablation (one change vs `base` seed 0): drop the 360 unsolved partial-label records; CPU 102.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$(dirname "$0")"
PY=/workspace/venvs/clr/bin/python
E=runs/eg1
echo "ablation wrapper pid $$"
echo "=== $(date -u +%FT%TZ) cpu102 train base_solvedonly"
taskset -c 102 $PY demo/ft_learner.py train --model SmolLM2-135M --records runs/w0/env_explore/records.jsonl --majority-keep 139 \
  --top-layers 10 --pack 4 --epochs 1 --variant base --solved-only --out $E/base_solvedonly 2>&1 | grep -v -i "warn\|identifier\|detach\|tot +="
taskset -c 102 $PY demo/ft_learner.py eval --model SmolLM2-135M --views $E/views_eval.jsonl --adapter $E/base_solvedonly/adapter.pt \
  --out $E/preds_base_solvedonly.jsonl 2>&1 | grep -v -i "warn\|identifier"
echo "=== $(date -u +%FT%TZ) cpu102 done"
