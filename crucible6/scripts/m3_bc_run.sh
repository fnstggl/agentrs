#!/bin/bash
# M3 (B)(i) behaviour-cloning capacity diagnostic (lead D6-57/58; plan EL_M3_pilots.md section 13).
# DIAGNOSTIC ONLY - NOT TRACK A EVIDENCE.
# CPUs 24-39 and 80-95 only, bounded with taskset (WS-N is on 48-55; 40-47 is the lead's).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-/workspace/crucible6-runs/m3-pilots/bc}
PY=/workspace/venvs/crucible/bin/python
CB_S0=/workspace/crucible6-runs/m3-pilots/l1ir_cb/F2-L1i-r-nochannel-cb-s0
run() {
  local cpus=$1; shift
  env PYTHONPATH=src:scripts JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" taskset -c "$cpus" "$PY" scripts/m3_bc_diagnostic.py "$@"
}
mkdir -p "$OUT/data"
echo "$(date +%T) start (git $(git rev-parse --short HEAD))" | tee -a "$OUT/run.log"

# 1. teacher data and checks
run 24-31 collect --split train --out "$OUT/data" > "$OUT/data/collect_train.stdout" 2>&1 &
run 32-35 collect --split val --out "$OUT/data" > "$OUT/data/collect_val.stdout" 2>&1 &
run 36-39 collect --split val --speak --out "$OUT/data" > "$OUT/data/collect_val_speaking.stdout" 2>&1 &
run 80-87 check-evaluator --run "$CB_S0" --out "$OUT/data/check_evaluator.json" > "$OUT/data/check_evaluator.stdout" 2>&1 &
wait
run 80-87 check-runpair --data "$OUT/data" --n 16 > "$OUT/data/check_runpair.stdout" 2>&1
echo "$(date +%T) data done" | tee -a "$OUT/run.log"

# 2. four clones (two clones x two bodies), 8 CPUs each
run 24-31 train --clone ia --body 0 --out "$OUT/clone_ia" > "$OUT/train_ia_b0.stdout" 2>&1 &
run 32-39 train --clone ia --body 1 --out "$OUT/clone_ia" > "$OUT/train_ia_b1.stdout" 2>&1 &
run 80-87 train --clone ib --diagnostic-privileged --body 0 --out "$OUT/clone_ib" > "$OUT/train_ib_b0.stdout" 2>&1 &
run 88-95 train --clone ib --diagnostic-privileged --body 1 --out "$OUT/clone_ib" > "$OUT/train_ib_b1.stdout" 2>&1 &
wait
echo "$(date +%T) training done" | tee -a "$OUT/run.log"

# 3. evaluation, then the frozen reading
run 24-39 evaluate --clone ia --run "$OUT/clone_ia" > "$OUT/evaluate_ia.stdout" 2>&1 &
run 80-95 evaluate --clone ib --diagnostic-privileged --run "$OUT/clone_ib" > "$OUT/evaluate_ib.stdout" 2>&1 &
wait
run 24-27 report --base "$OUT" > "$OUT/report.stdout" 2>&1
echo "$(date +%T) done" | tee -a "$OUT/run.log"
(cd "$OUT" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS)
