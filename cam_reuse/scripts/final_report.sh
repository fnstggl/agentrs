#!/bin/bash
# Regenerate every comparison table of RESULTS.md from the run directories (CAM Live LC records imported read-only).
# Output: $CAM_REUSE_HOME/experiments/report/*.md
X=${X:-/workspace/cam-reuse/experiments}
PY=/workspace/cam-reuse/venvs/cam-reuse/bin/python
R=$X/report; mkdir -p $R
cd "$(dirname "$0")/.."
LC=$X/camlive_lc
A=$X/pathA
FROZEN="$A/frozen_all1,$A/cycle1/eval_frozen,$A/cycle1/eval_frozen_s12"
# 1. held-out features of the same world: every Path A arm vs frozen Ornith (3 seeds) and CAM Live's transfer arms
$PY scripts/report.py \
  "frozen=$FROZEN" \
  "memory_raw=$A/cycle1/eval_memory_raw,$A/cycle1/eval_memory_raw_s12" \
  "memory_facts=$A/cycle1/eval_memory_facts" \
  "memory_oel=$A/cycle1/eval_memory" \
  "memory_raw_otherworld=$A/cycle1/eval_memory_raw_xworld" \
  "lora_raw=$A/cycle1/eval_lora_raw" \
  "lora_raw_practice=$A/cycle1/eval_lora_raw_practice" \
  "lora_oel=$A/cycle1/eval_lora" \
  "lora_oel_otherworld=$A/cycle1/eval_lora_xworld" \
  "lora_sdpo=$A/sdpo1/eval_lora" \
  "camlive_E=$LC/v2_p3_E/w*" "camlive_Ef=$LC/v2_p3_Ef/w*" \
  "uniform=$X/baselines/uniform_all1/w[0-7]" \
  --features test \
  --pairs memory_raw:frozen,memory_facts:frozen,memory_oel:frozen,memory_raw_otherworld:frozen,memory_raw:memory_raw_otherworld,lora_raw:frozen,lora_raw_practice:frozen,lora_oel:frozen,lora_sdpo:frozen,memory_facts:lora_raw,frozen:camlive_E \
  --md $R/heldout_features.md
# 2. facts-teacher consolidation (R2f / R2g): 30 and 120 steps, worlds 0-3 and 4-7
$PY scripts/report.py "frozen=$FROZEN" \
  "lora_facts30=$A/cycle1/eval_lora_raw_best30tail,$A/cycle1/eval_lora_raw_best30tail_w4-7" \
  "lora_facts30_w4-7=$A/cycle1/eval_lora_raw_best30tail_w4-7" \
  "lora_facts120=$A/cycle1/eval_lora_raw_best120tail,$A/cycle1/eval_lora_raw_best120tail_w4-7" \
  "lora_facts120_w4-7=$A/cycle1/eval_lora_raw_best120tail_w4-7" \
  "memory_facts=$A/cycle1/eval_memory_facts" "lora_raw=$A/cycle1/eval_lora_raw" "lora_oel=$A/cycle1/eval_lora" \
  --features test --pairs lora_facts30:frozen,lora_facts30_w4-7:frozen,lora_facts120:frozen,lora_facts120_w4-7:frozen,memory_facts:lora_facts30,lora_facts30:lora_oel \
  --md $R/facts_consolidation.md
# 3. lifetime with growing grounded memory vs frozen on the same objective sequence (objectives 0-7: train then test)
$PY scripts/report.py "lifetime_facts=$A/lifetime_facts" "frozen_first=$A/frozen_all1" --pairs lifetime_facts:frozen_first --md $R/lifetime_all.md
$PY scripts/report.py "lifetime_facts=$A/lifetime_facts" "frozen_first=$A/frozen_all1" --from-obj 4 --pairs lifetime_facts:frozen_first --md $R/lifetime_obj4-7.md
# 3b. lifetime with repeated consolidation (R6): weights-only blocks vs memory lifetime vs frozen; retention revisit
$PY scripts/report.py "weights_lifetime=$A/lifetime_consolidate/act_b*/g*" "memory_lifetime=$A/lifetime_facts" "frozen=$A/frozen_all1" \
  --from-obj 2 --pairs weights_lifetime:frozen,memory_lifetime:frozen,memory_lifetime:weights_lifetime --md $R/lifetime_consolidate.md
$PY scripts/report.py "revisit_final_adapters=$A/lifetime_consolidate/revisit/g*" "frozen=$A/frozen_all1" --features train \
  --pairs revisit_final_adapters:frozen --md $R/lifetime_consolidate_retention.md
# 3c. adapters + the same facts in context (R2h)
$PY scripts/report.py "frozen=$FROZEN" "lora_plus_memory=$A/cycle1/eval_lora_memory_facts120" "memory_facts=$A/cycle1/eval_memory_facts" \
  "lora_facts120=$A/cycle1/eval_lora_raw_best120tail,$A/cycle1/eval_lora_raw_best120tail_w4-7" --features test \
  --pairs lora_plus_memory:memory_facts,lora_plus_memory:lora_facts120 --md $R/additivity.md
cp $X/report/probe_table.md $R/probe_table.md 2>/dev/null || true
# 4. train features, first attempt: frozen Ornith vs CAM Live LC
$PY scripts/report.py "frozen=$A/frozen_all1" "camlive_L=$LC/v2_p1_L/w*" "camlive_NL=$LC/v2_p1_NL/w*" \
  --to-obj 3 --pairs frozen:camlive_L --md $R/train_first_attempt.md
# 5. Path B on unseen worlds
for d in $X/pathB/eval_*/; do d=${d%/}
  n=$(basename $d)
  $PY scripts/report.py "${n}_learn=$d/arrow/w*" "${n}_frozenW=$d/arrow_nl/w*" "uniform=$X/baselines/uniform_all1/w*" \
    --pairs ${n}_learn:uniform,${n}_frozenW:uniform --md $R/pathB_$n.md > /dev/null
done
mkdir -p results && cp $R/*.md results/ && ls results
