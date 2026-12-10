#!/bin/bash
# Stage-0 gates G1 (A* oracle-in-context) and G2 (A0 blind) on dev world 0, CPU 103, one thread, sequential.
# Order: 360M A*, 360M A0, Qwen3-0.6B A*, Qwen3-0.6B A0, Qwen3-1.7B A* (first 200 views = 20 per family).
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$(dirname "$0")"
PY=/workspace/venvs/clr/bin/python
R=runs/w0
run() { # model arm limit
  sys="$R/manual.txt"; [ "$2" = oracle ] && sys="$R/manual.txt $R/oracle.txt"
  echo "=== $(date -u +%FT%TZ) start $1 $2 limit=$3"
  taskset -c 103 $PY demo/reader_eval.py --model $1 --views $R/views.jsonl --system $sys \
     --out $R/preds_$2_$1.jsonl --limit $3 2>&1 | grep -v -i "warn\|identifier\|deprecated"
  echo "=== $(date -u +%FT%TZ) end $1 $2"
}
run SmolLM2-360M oracle 0
run SmolLM2-360M blind 0
run Qwen3-0.6B oracle 0
run Qwen3-0.6B blind 0
run Qwen3-1.7B oracle 200
echo "=== ALL DONE $(date -u +%FT%TZ)"
