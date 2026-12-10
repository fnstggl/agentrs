#!/bin/bash
# Extra CPUs 100-102 (granted by the coordinator 08:33): extend the Stage-0 reader checks; reader_eval resumes by id.
#   lane 100: Qwen3-1.7B A* to 200 items (20 / family)
#   lane 101: Qwen3-0.6B A* then A0 to 300 items (30 / family)
#   lane 102: SmolLM2-360M A* then A0 to 300 items; then a second CoT probe (Qwen3-0.6B thinking, 12 more items)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$(dirname "$0")"
PY=/workspace/venvs/clr/bin/python
R=runs/w0
run() { # cpu model arm limit
  sys="$R/manual.txt"; [ "$3" = oracle ] && sys="$R/manual.txt $R/oracle.txt"
  echo "=== $(date -u +%FT%TZ) cpu$1 start $2 $3 limit=$4"
  taskset -c $1 $PY demo/reader_eval.py --model $2 --views $R/views.jsonl --system $sys --out $R/preds_$3_$2.jsonl \
    --limit $4 2>&1 | grep -v -i "warn\|identifier\|deprecated"
  echo "=== $(date -u +%FT%TZ) cpu$1 end $2 $3"
}
( echo "lane100 pid $BASHPID"; run 100 Qwen3-1.7B oracle 200 ) > $R/lane100.log 2>&1 &
( echo "lane101 pid $BASHPID"; run 101 Qwen3-0.6B oracle 300; run 101 Qwen3-0.6B blind 300 ) > $R/lane101.log 2>&1 &
( echo "lane102 pid $BASHPID"; run 102 SmolLM2-360M oracle 300; run 102 SmolLM2-360M blind 300
  echo "=== $(date -u +%FT%TZ) cpu102 CoT probe 2"
  taskset -c 102 $PY demo/cot_probe.py --model Qwen3-0.6B --views $R/views.jsonl --system $R/manual.txt $R/oracle.txt \
    --ids $R/cot_ids2.txt --think 400 --out $R/cot2_oracle_Qwen3-0.6B.jsonl 2>&1 | grep -v -i "warn\|identifier"
  echo "=== $(date -u +%FT%TZ) cpu102 done" ) > $R/lane102.log 2>&1 &
echo "lanes wrapper pid $$"
wait
