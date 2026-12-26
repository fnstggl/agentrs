#!/usr/bin/env bash
# Phase-1 verification of the part-engine continual learner. $0: no model/API call anywhere.
# Generated code (library parts, recovered model programs) runs only in swm2.carc.sandbox.
# Outputs (counts only) go to $PHASE1_OUT (default /tmp/phase1_out); data stay in /home/user/carc.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-/home/user/carc/venv/bin/python}
export PHASE1_OUT=${PHASE1_OUT:-/tmp/phase1_out}
mkdir -p "$PHASE1_OUT"
$PY item1_representation.py                       # item 1
$PY item23_abstraction_dedup.py --scope sel       # items 2, 3 (786 probe grids)
$PY item23_abstraction_dedup.py --scope probes    # item 3 counterfactual: the 4 built-in probe grids
$PY replay_calibration.py                         # per-batch library snapshots + records (needed by 2b, 5, 6, 8)
$PY item4_fallback.py                             # item 4
$PY item7_failure.py                              # item 7
$PY item56_credit_search.py credit                # item 5
$PY item5c_reverse_blame.py                      # item 5 (reverse blame, latent)
$PY item56_credit_search.py cross                 # item 5 (cross-task)
$PY item5b_coverage.py                            # item 5 (transfer coverage)
$PY item56_credit_search.py search                # item 6 (prequential)
$PY item2b_lift.py                                # item 2 (parameterisation by literal lifting)
$PY item4b_derived.py                             # item 4 (selection logic in discarded programs)
$PY item6b_scale.py                               # item 6 (search as the library grows)
$PY item8_engineering.py all --workers 8 16       # item 8
