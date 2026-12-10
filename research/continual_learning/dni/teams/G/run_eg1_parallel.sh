#!/bin/bash
# E-G1 remainder, parallel over CPUs 100 / 101 / 103 (replaces the sequential tail of run_eg1.sh after the
# coordinator granted CPUs 100-102). Same arguments as run_eg1.sh.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$(dirname "$0")"
PY=/workspace/venvs/clr/bin/python
E=runs/eg1
V=$E/views_eval.jsonl
TR="--model SmolLM2-135M --records runs/w0/env_explore/records.jsonl --majority-keep 139 --top-layers 10 --pack 4 --epochs 1"
EV="--model SmolLM2-135M --views $V"
waitpid() { while kill -0 "$1" 2>/dev/null; do sleep 20; done; }
F="grep -v -i warn\|identifier\|detach\|tot +="
( echo "laneA pid $BASHPID"; waitpid 363357
  echo "=== $(date -u +%FT%TZ) cpu100 train base"
  taskset -c 100 $PY demo/ft_learner.py train $TR --variant base --out $E/base 2>&1 | grep -v -i "warn\|identifier\|detach\|tot +="
  echo "=== $(date -u +%FT%TZ) cpu100 eval base"
  taskset -c 100 $PY demo/ft_learner.py eval $EV --adapter $E/base/adapter.pt --out $E/preds_base.jsonl 2>&1 | grep -v -i "warn\|identifier"
  echo "=== $(date -u +%FT%TZ) cpu100 done" ) > $E/laneA.log 2>&1 &
( echo "laneB pid $BASHPID"; waitpid 342911
  echo "=== $(date -u +%FT%TZ) cpu103 eval ops"
  taskset -c 103 $PY demo/ft_learner.py eval $EV --adapter $E/ops/adapter.pt --out $E/preds_ops.jsonl 2>&1 | grep -v -i "warn\|identifier"
  echo "=== $(date -u +%FT%TZ) cpu103 restart-check eval ops (fresh process)"
  taskset -c 103 $PY demo/ft_learner.py eval $EV --adapter $E/ops/adapter.pt --out $E/preds_ops_restart.jsonl 2>&1 | grep -v -i "warn\|identifier"
  echo "=== $(date -u +%FT%TZ) cpu103 done" ) > $E/laneB.log 2>&1 &
( echo "laneC pid $BASHPID"; waitpid 363358
  echo "=== $(date -u +%FT%TZ) cpu101 eval blind"
  taskset -c 101 $PY demo/ft_learner.py eval $EV --out $E/preds_blind.jsonl 2>&1 | grep -v -i "warn\|identifier"
  echo "=== $(date -u +%FT%TZ) cpu101 done" ) > $E/laneC.log 2>&1 &
echo "eg1-parallel wrapper pid $$"
wait
