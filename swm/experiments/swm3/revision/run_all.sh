#!/usr/bin/env bash
# Launcher of the BMRE stage-1 evaluation (CPU only, no API calls, ~40 min on 4 cores).
#   bash experiments/swm3/revision/run_all.sh            (from the swm/ track root)
# 1. unit tests  2. meta-learning curricula + experience-scaling test (writes meta_priors_k80.json)
# 3. main comparison of all arms on the same seeded streams (uses the K=80 priors)  4. markdown tables
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH=src
PY=${PY:-python3}
OUT=results/swm3/revision
mkdir -p "$OUT"
/home/user/carc/venv/bin/python -m pytest -q tests/swm2/revision
$PY experiments/swm3/revision/run_meta.py --reps 3 --test-same 12 --test-held 16 --out "$OUT/meta" | tee "$OUT/meta_log.txt"
$PY experiments/swm3/revision/run_bench.py --streams 100 --seed0 100000 --priors "$OUT/meta_priors_k80.json" \
    --out "$OUT/main" | tee "$OUT/main_log.txt"
$PY experiments/swm3/revision/report.py "$OUT/main_summary.json" --metric correct action_correct final_correct \
    noise_attr false_change detected delay component_correct retention adapt_cost regret probes > "$OUT/main_tables.md"
$PY experiments/swm3/revision/make_tables.py > "$OUT/tables.md"
gzip -f "$OUT/main_records.jsonl" "$OUT/meta_records.jsonl"
