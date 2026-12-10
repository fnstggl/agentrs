#!/bin/bash
# After the G1/G2 queue (wrapper PID given as $1) exits: G5 reader determinism -> CoT fix probes (Qwen3-0.6B thinking,
# 12 single-case items; Qwen3-1.7B thinking, 9 X1 / C2 / X3 items) -> memory-arm smoke streams (135M, 20 experiences each) -> E-G1 (run_eg1.sh). CPU 103.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$(dirname "$0")"
echo "wrapper pid $$ (waiting for $1)"
while kill -0 "$1" 2>/dev/null; do sleep 30; done
PY=/workspace/venvs/clr/bin/python
R=runs/w0
step() { echo "=== $(date -u +%FT%TZ) $*"; }
step G5 determinism: fresh-process rerun of 20 A* items, SmolLM2-360M
taskset -c 103 $PY g5_determinism.py SmolLM2-360M oracle 20
step CoT probe Qwen3-0.6B thinking
taskset -c 103 $PY demo/cot_probe.py --model Qwen3-0.6B --views $R/views.jsonl --system $R/manual.txt $R/oracle.txt \
  --ids $R/cot_ids.txt --think 400 --out $R/cot_oracle_Qwen3-0.6B.jsonl 2>&1 | grep -v -i "warn\|identifier"
step CoT probe Qwen3-1.7B thinking on N2 / N3 forms it fails without reasoning
taskset -c 103 $PY demo/cot_probe.py --model Qwen3-1.7B --views $R/views.jsonl --system $R/manual.txt $R/oracle.txt \
  --ids $R/cot17_ids.txt --think 512 --out $R/cot_oracle_Qwen3-1.7B.jsonl 2>&1 | grep -v -i "warn\|identifier"
for arm in cache bm25 hybrid rulenotes selfnotes; do
  step memory smoke $arm
  taskset -c 103 $PY -m policydesk.env --world 0 --n 20 --learner "$PY demo/memory_arms.py --arm $arm --model SmolLM2-135M" \
    --dir $R/mem_smoke_$arm --save-dir $R/mem_smoke_$arm/state 2>&1 | grep -v -i "warn\|identifier" | \
    $PY -c "import json,sys; d=json.loads(sys.stdin.read()); print(json.dumps({k: d[k] for k in ('messages','n_violations','pass')}), json.dumps(d['stream']))"
done
step E-G1
./run_eg1.sh
step POST DONE
