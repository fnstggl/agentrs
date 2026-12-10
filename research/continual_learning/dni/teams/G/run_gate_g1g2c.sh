#!/bin/bash
# Stage-0 gates G1 (A* oracle-in-context) and G2 (A0 blind) on dev world 0, CPU 103, one thread, sequential.
# CPU 103 is time-shared with two other teams' jobs, so item counts are bounded (views are family round-robin
# ordered: the first 10k views hold k items of every family).
# 360M: first 300 (30 / family), both arms (A* already clearly failing at 73 items). Qwen3-0.6B: first 300 (30 / family) both arms. Qwen3-1.7B: A* first 200 (20 / family).
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$(dirname "$0")"
echo "wrapper pid $$"
PY=/workspace/venvs/clr/bin/python
R=runs/w0
run() { # model arm limit
  sys="$R/manual.txt"; [ "$2" = oracle ] && sys="$R/manual.txt $R/oracle.txt"
  echo "=== $(date -u +%FT%TZ) start $1 $2 limit=$3"
  taskset -c 103 $PY demo/reader_eval.py --model $1 --views $R/views.jsonl --system $sys \
     --out $R/preds_$2_$1.jsonl --limit $3 2>&1 | grep -v -i "warn\|identifier\|deprecated"
  echo "=== $(date -u +%FT%TZ) end $1 $2"
}
run SmolLM2-360M oracle 300
run SmolLM2-360M blind 300
run Qwen3-0.6B oracle 300
run Qwen3-1.7B oracle 200
run Qwen3-0.6B blind 300
echo "=== ALL DONE $(date -u +%FT%TZ)"
