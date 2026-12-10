#!/bin/bash
# E-G1 second seed (order, operator draws, majority subsample): ops on CPU 101 now; base on CPU 103 after laneB.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$(dirname "$0")"
PY=/workspace/venvs/clr/bin/python
E=runs/eg1
V=$E/views_eval.jsonl
TR="--model SmolLM2-135M --records runs/w0/env_explore/records.jsonl --majority-keep 139 --top-layers 10 --pack 4 --epochs 1 --seed 1"
EV="--model SmolLM2-135M --views $V"
waitpid() { while kill -0 "$1" 2>/dev/null; do sleep 20; done; }
( echo "laneD pid $BASHPID"
  echo "=== $(date -u +%FT%TZ) cpu101 train ops seed1"
  taskset -c 101 $PY demo/ft_learner.py train $TR --variant ops --out $E/ops_s1 2>&1 | grep -v -i "warn\|identifier\|detach\|tot +="
  taskset -c 101 $PY demo/ft_learner.py eval $EV --adapter $E/ops_s1/adapter.pt --out $E/preds_ops_s1.jsonl 2>&1 | grep -v -i "warn\|identifier"
  echo "=== $(date -u +%FT%TZ) cpu101 done" ) > $E/laneD.log 2>&1 &
( echo "laneE pid $BASHPID"; waitpid 385080
  echo "=== $(date -u +%FT%TZ) cpu103 train base seed1"
  taskset -c 103 $PY demo/ft_learner.py train $TR --variant base --out $E/base_s1 2>&1 | grep -v -i "warn\|identifier\|detach\|tot +="
  taskset -c 103 $PY demo/ft_learner.py eval $EV --adapter $E/base_s1/adapter.pt --out $E/preds_base_s1.jsonl 2>&1 | grep -v -i "warn\|identifier"
  echo "=== $(date -u +%FT%TZ) cpu103 done" ) > $E/laneE.log 2>&1 &
echo "seed1 wrapper pid $$"
wait
