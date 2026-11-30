#!/bin/bash
# Regenerate every comparison table of RESULTS.md from the run directories (CAM Live LC records imported read-only).
# Output: $CAM_REUSE_HOME/experiments/report/*.md
X=${X:-/workspace/cam-reuse/experiments}
PY=/workspace/cam-reuse/venvs/cam-reuse/bin/python
R=$X/report; mkdir -p $R
cd "$(dirname "$0")/.."
LC=$X/camlive_lc
# 1. held-out features (test), weights-only Path A arms vs frozen / memory / CAM Live transfer
$PY scripts/report.py \
  "frozen=$X/pathA/cycle1/eval_frozen" \
  "frozen_first=$X/pathA/frozen_all1" \
  "memory_oel=$X/pathA/cycle1/eval_memory" \
  "memory_raw=$X/pathA/cycle1/eval_memory_raw" \
  "lora_oel=$X/pathA/cycle1/eval_lora" \
  "lora_raw=$X/pathA/cycle1/eval_lora_raw" \
  "lora_oel_xworld=$X/pathA/cycle1/eval_lora_xworld" \
  "lora_oel_c2=$X/pathA/cycle2/eval_lora" \
  "memory_oel_c2=$X/pathA/cycle2/eval_memory" \
  "lora_sdpo=$X/pathA/sdpo1/eval_lora" \
  "camlive_E=$LC/v2_p3_E/w*" "camlive_Ef=$LC/v2_p3_Ef/w*" \
  "uniform=$X/baselines/uniform_all1/w[0-7]" \
  --features test \
  --pairs lora_oel:frozen,memory_oel:frozen,lora_raw:frozen,memory_raw:frozen,lora_oel_xworld:frozen,lora_oel:lora_oel_xworld,lora_oel_c2:frozen,lora_sdpo:frozen,frozen:camlive_E \
  --md $R/heldout_features.md
# 2. train features, first attempt: frozen Ornith vs CAM Live LC
$PY scripts/report.py "frozen=$X/pathA/frozen_all1" "camlive_L=$LC/v2_p1_L/w*" "camlive_NL=$LC/v2_p1_NL/w*" \
  --to-obj 3 --pairs frozen:camlive_L --md $R/train_first_attempt.md
# 3. Path B on unseen worlds
for d in $X/pathB/eval_*; do
  n=$(basename $d)
  $PY scripts/report.py "${n}_learn=$d/arrow/w*" "${n}_frozenW=$d/arrow_nl/w*" "uniform=$X/baselines/uniform_all1/w[0-7]" \
    "frozen_ornith=$X/pathA/frozen_all1" --pairs ${n}_learn:uniform,${n}_frozenW:uniform --md $R/pathB_$n.md
done
ls $R
