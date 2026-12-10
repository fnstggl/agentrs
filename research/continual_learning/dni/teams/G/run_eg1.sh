#!/bin/bash
# E-G1 discovery probe (H-G1): verified PolicyDesk records -> LoRA weights on SmolLM2-135M, retrieval off.
# Sequential on CPU 103, one thread (CPU 103 is shared, so the probe is bounded): records = the exploring actor's
# 1,000 audited records, class-balanced by --majority-keep 139 (all 360 unsolved + 101 solved non-majority + 139
# majority-action solved = 600); 1 epoch; LoRA r16 on attention of the top 10 / 30 layers; 4 records per step.
# Order puts the key arm first: train ops -> eval ops, eval blind -> restart check -> train base -> eval base.
# Eval families: TA / TB / TC (first 30 each in view order), X4 (all 50), F (first 30) via --families + --first.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$(dirname "$0")"
echo "wrapper pid $$"
PY=/workspace/venvs/clr/bin/python
REC=runs/w0/env_explore/records.jsonl
E=runs/eg1
V=$E/views_eval.jsonl
step() { echo "=== $(date -u +%FT%TZ) $*"; }
$PY - <<'PYEOF'
import json, collections
v = [json.loads(x) for x in open("runs/w0/views.jsonl")]
cap = {"TA": 30, "TB": 30, "TC": 30, "X4": 50, "F": 30}
n = collections.Counter(); out = []
for x in v:
    f = x["id"].split("-")[0]
    if f in cap and n[f] < cap[f]:
        n[f] += 1; out.append(x)
open("runs/eg1/views_eval.jsonl", "w").write("".join(json.dumps(x) + "\n" for x in out))
print("eval views", dict(n))
PYEOF
TR="--model SmolLM2-135M --records $REC --majority-keep 139 --top-layers 10 --pack 4 --epochs 1"
EV="--model SmolLM2-135M --views $V"
step train ops
taskset -c 103 $PY demo/ft_learner.py train $TR --variant ops --out $E/ops 2>&1 | grep -v -i "warn\|identifier\|detach\|tot +="
step eval ops
taskset -c 103 $PY demo/ft_learner.py eval $EV --adapter $E/ops/adapter.pt --out $E/preds_ops.jsonl 2>&1 | grep -v -i "warn\|identifier"
step eval blind
taskset -c 103 $PY demo/ft_learner.py eval $EV --out $E/preds_blind.jsonl 2>&1 | grep -v -i "warn\|identifier"
step restart-check: second fresh-process evaluation of ops
taskset -c 103 $PY demo/ft_learner.py eval $EV --adapter $E/ops/adapter.pt --out $E/preds_ops_restart.jsonl 2>&1 | grep -v -i "warn\|identifier"
step train base
taskset -c 103 $PY demo/ft_learner.py train $TR --variant base --out $E/base 2>&1 | grep -v -i "warn\|identifier\|detach\|tot +="
step eval base
taskset -c 103 $PY demo/ft_learner.py eval $EV --adapter $E/base/adapter.pt --out $E/preds_base.jsonl 2>&1 | grep -v -i "warn\|identifier"
step ALL DONE
