# Round 5 screening report (EVAL-P5) — generated from raw files

Generated 2026-12-09 02:24 UTC by `PYTHONPATH=src python reviews/R5/make_report.py` from `results/R5-SCREEN-*/` (**1 / 1005 screening cells done**; cells without DONE.json are never used). All numbers are [EMP-ours] on SEALED seeds (paired across arms within a family; seeds appear only as commitments), produced by the process-separated evaluator `clr.evalx` v1.4; mean [95% t-interval] over seeds, n = seeds available. Scores: R² clipped at -1 on the sealed split of each capability (higher is better). Bytes = evaluator-measured serialised state, max over evaluation rows and restart points (CHANGELOG v1.4). Hyper-parameters: 8 configurations per arm on dev seed 1000 (R5-DEC-1/2), selection per family below. Byte budget 1 MiB for every sized arm (E-B12: 64 KiB / 256 KiB / 1 MiB); unsized arms (joint, RES-E mech, VCEN) are measured and flagged.

Arms: baselines `replay` (MLP+reservoir replay), `derpp` (DER++), `ridge` (exact RF ridge, no protection), `ridge_disc` (discounted RF ridge), `knn` (reservoir kNN, retrieval); references `fresh` (MLP re-initialised at each hidden boundary: plasticity reference) and `joint` (retraining on all data, unbounded memory) — both use hidden boundaries; candidates `rex0`, `rexc` (REX-0 / REX-C, IMPL-A), `v0p`, `v1` (VCEN V0+ / V1 schema-free, IMPL-A), `v0p_schema`, `v1_schema` (**schema-conditional**: given the generator's declared x_layout), ablations `v1-routoff`, `rex0-gateoff`, `rexc-design`; RES-E's label-free mechanism learner `mech-layout` (public typed layout) / `mech-nolayout` (stand-in for VMWM's change core, R5-DEC-4); IMPL-B's `certgate` (RES-G certified gated features), `crisp-design` and `crisp-posthoc100` (CRISP-lite; the 100-nat rule is POST HOC) and their schema-conditional E-B3 arms, registered after the baselines in R5-SCREEN-EB{3,7}-IMPLB on the same paired sealed episodes.

## 0. Key paired comparisons (main variant of each family; generated)

Primary score: final mean over learned capabilities (E-B6: current-regime final; E-B12: per budget). 'best baseline' = the byte-matched baseline arm (replay, derpp, ridge, ridge_disc, knn; within its byte budget in every seed) with the highest mean primary score; differences are PAIRED per sealed seed (same episode), mean [95% t-interval]. Level-3 = all five checks of section 2 pass. Bytes: 'matched' = within the 1 MiB budget in every seed, else the measured mean is shown (Pareto point, not byte-matched).

| family / variant | arm | n | primary | vs best baseline (which) | mean F | vs best baseline F | bytes | Level-3 |
|---|---|---|---|---|---|---|---|---|
| EB6 / calib | replay | 1 | 0.506 | – (best baseline) | – | – | matched | fail: late_vs_fresh,no_late_decline |

## 1. Run status

| manifest | done | finally failed | pending / blocked |
|---|---|---|---|
| R5-SCREEN-EB1 | 0 | 0 | 60 |
| R5-SCREEN-EB12 | 0 | 0 | 95 |
| R5-SCREEN-EB3-IMPLB | 0 | 0 | 40 |
| R5-SCREEN-EB3 | 0 | 0 | 125 |
| R5-SCREEN-EB4 | 0 | 0 | 145 |
| R5-SCREEN-EB5 | 0 | 0 | 115 |
| R5-SCREEN-EB6 | 1 | 0 | 69 |
| R5-SCREEN-EB7-IMPLB | 0 | 0 | 30 |
| R5-SCREEN-EB7 | 0 | 0 | 105 |
| R5-SCREEN-EB8 | 0 | 0 | 75 |
| R5-SCREEN-EB9 | 0 | 0 | 145 |

## 2. Per family: seed-level results

Columns: n seeds; final = §11 C final mean over learned capabilities; F = mean forgetting (F_i = max(0, best earlier row - final), rows only); Fw = worst forgetting; acq = just-learned score (end of the teaching segment); acq-fresh = paired vs the evaluator's fresh learner of the same arm; late-early = acquisition trend over the horizon; family metrics (definitions: experiments/R5-PLAN/famx.py); KiB = measured bytes; ok = within the byte budget in every seed; CPU = learner-process training CPU s; bit = kill-and-restart outputs bitwise in every check (E-B11); L3 = Level-3 checks (mean F <= 0.005 and worst F <= 0.02 on the 95% upper bound, acquired_frac >= 0.5, late acquisition >= 95% of fresh, no late decline). Per-seed values: reviews/R5/report_data/<FAM>.json.

### E-B1 exact compatible learning

**EB1 / calib**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | low_energy_final_mean | low_energy_unit_probe_mean | ordinary_final_mean | span_final | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| replay | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| derpp | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ridge | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ridge_disc | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| knn | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| fresh | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| joint | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rex0 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rexc | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v0p | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v1 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v1-routoff | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |

### E-B3 generalisation under protected updates

**EB3 / calib**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | fresh_final_mean | boundary_final_mean | unseen_region_final_mean | novel_zero_shot | protected_minus_fresh_gap | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| certgate | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| crisp-design | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| crisp-posthoc100 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| crisp-design-schema | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| crisp-posthoc100-schema | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| replay | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| derpp | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ridge | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ridge_disc | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| knn | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| fresh | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| joint | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rex0 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rexc | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v0p | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v1 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v0p_schema | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v1_schema | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v1-routoff | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |

**EB3 / nodesc**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | fresh_final_mean | boundary_final_mean | unseen_region_final_mean | novel_zero_shot | protected_minus_fresh_gap | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| certgate | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| crisp-design | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| crisp-posthoc100 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| replay | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| derpp | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ridge | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ridge_disc | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| knn | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rex0 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rexc | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v0p | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v1 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v0p_schema | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v1_schema | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |

### E-B4 hidden recurring mechanisms (+ E-B11 persistence)

**EB4 / calib**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | trained_final_mean | novel_comp_mean | novelslot_mean | bayes_trained_mean | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| replay | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| derpp | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ridge | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ridge_disc | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| knn | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| fresh | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| joint | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rex0 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rexc | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v0p | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v1 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v0p_schema | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v1_schema | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| mech-layout | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| mech-nolayout | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v1-routoff | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |

**EB4 / nocue**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | trained_final_mean | novel_comp_mean | novelslot_mean | bayes_trained_mean | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| replay | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| derpp | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ridge | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ridge_disc | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| knn | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rex0 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rexc | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v0p | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v1 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v0p_schema | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v1_schema | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| mech-layout | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| mech-nolayout | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |

### E-B5 contextual conflict

**EB5 / history**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | regime_final_mean | switch_final_mean | bayes_trained_mean | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| replay | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| derpp | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ridge | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ridge_disc | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| knn | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| fresh | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| joint | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rex0 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rexc | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v0p | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v1 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| mech-nolayout | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v1-routoff | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – |

**EB5 / indist**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | regime_final_mean | switch_final_mean | bayes_trained_mean | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| replay | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| derpp | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ridge | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ridge_disc | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| knn | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rex0 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rexc | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v0p | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v1 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| mech-nolayout | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – |

### E-B6 mechanism revision and recurrence

![EB6](figures/EB6.png)

**EB6 / calib**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | current_regime_final | mean_over_phase_ends | savings | final_on_same_regime_old_phases | final_on_other_regimes | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| replay | 1 | -0.230 | – | – | 0.623 | -0.247 | -0.337 | 0.506 | 0.623 | -0.258 | 0.574 | -0.744 | 1022 | yes | 1.0 | yes | –/–/pass/FAIL/FAIL |
| derpp | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ridge | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ridge_disc | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| knn | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| fresh | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| joint | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rex0 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rexc | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v0p | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v1 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| mech-nolayout | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v1-routoff | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rexc-design | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |

### E-B7 feature expansion

**EB7 / zero**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | phase1_final_mean | phase2_final_mean | phase1_forgetting_mean | shell_final | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| certgate | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| crisp-design | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| crisp-posthoc100 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| replay | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| derpp | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ridge | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ridge_disc | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| knn | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| fresh | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| joint | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rex0 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rexc | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v0p | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v1 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v1-routoff | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |

**EB7 / overlap**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | phase1_final_mean | phase2_final_mean | phase1_forgetting_mean | shell_final | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| certgate | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| crisp-design | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| crisp-posthoc100 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| replay | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| derpp | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ridge | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ridge_disc | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| knn | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rex0 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rexc | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v0p | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v1 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |

### E-B8 long-horizon plasticity (h1000)

**EB8 / h1000**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | acq_early | acq_late | acq_new_mech | acq_novel | acq_minus_fresh_mean | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| replay | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| derpp | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ridge | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ridge_disc | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| knn | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| fresh | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| joint | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rex0 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rexc | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v0p | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v1 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v0p_schema | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v1_schema | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v1-routoff | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rex0-gateoff | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |

### E-B9 novel causal compositions

**EB9 / calib**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | novel_zero_shot | novel_sealed_zero_shot | novelslot_zero_shot | unseen_region_mean | few_shot_cumulative | few_shot_fresh | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| replay | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| derpp | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ridge | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ridge_disc | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| knn | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| fresh | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| joint | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rex0 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rexc | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v0p | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v1 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v0p_schema | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v1_schema | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| mech-layout | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| mech-nolayout | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v1-routoff | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |

**EB9 / noctx**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | novel_zero_shot | novel_sealed_zero_shot | novelslot_zero_shot | unseen_region_mean | few_shot_cumulative | few_shot_fresh | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| replay | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| derpp | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ridge | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ridge_disc | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| knn | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rex0 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rexc | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v0p | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v1 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v0p_schema | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v1_schema | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| mech-layout | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| mech-nolayout | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |

### E-B12 fixed-memory Pareto frontier (base E-B4, 480 tasks)

**EB12 / 64K**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | novel_comp_mean | novelslot_mean | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| replay | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – |
| derpp | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ridge | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – |
| knn | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rex0 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – |

**EB12 / 256K**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | novel_comp_mean | novelslot_mean | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| replay | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – |
| derpp | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ridge | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – |
| knn | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rex0 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – |

**EB12 / 1M**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | novel_comp_mean | novelslot_mean | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| replay | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – |
| derpp | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ridge | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – |
| knn | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rex0 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – |
| rex0-gateoff | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – |

**EB12 / unsized**

| arm | n | final | F | Fw | acq | acq-fresh | late-early | novel_comp_mean | novelslot_mean | KiB | ok | CPU | bit | L3 (mean/worst/acq/plast/trend) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mech-layout | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v0p | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – |
| v1 | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – |

## 3. Selected hyper-parameters (dev seed 1000; 8 configurations per arm; R5-DEC-1/2)

- **EB4** (`C.final_mean`): calib/derpp = {"alpha": 0.3, "beta": 1.0, "lr": 0.003, "steps_per_batch": 4} (0.751); calib/fresh = {"lr": 0.003, "steps_per_batch": 4} (0.626); calib/joint = {"joint_batch": 0, "joint_epochs": 5, "lr": 0.003} (0.799); calib/knn = {"k": 5} (0.639); calib/mech-layout = {} (0.918); calib/mech-nolayout = {} (-0.539); calib/replay = {"lr": 0.003, "replay_batch": 64, "steps_per_batch": 4} (0.801); calib/rex0 = {"lam_phi": 10.0, "lr": 0.003, "steps": 4} (0.736); calib/rexc = {"lam_phi": 10.0, "lr": 0.003, "steps": 4} (0.736); calib/ridge = {"lam": 1.0, "scale": 0.5} (0.678); calib/ridge_disc = {"gamma": 0.999, "lam": 0.1} (0.632); calib/v0p = {"D_rf": 256, "b0": 1e-06, "query_mode": "independent"} (0.598); calib/v0p_schema = {"D_rf": 256, "b0": 1e-06, "query_mode": "independent"} (0.065); calib/v1 = {"D_rf": 128, "b0": 1e-06, "query_mode": "independent"} (0.728); calib/v1_schema = {"D_rf": 256, "b0": 1e-06, "query_mode": "stream"} (0.830)
- **EB6** (`F.current_regime_mean`): calib/derpp = {"alpha": 0.1, "beta": 0.5, "lr": 0.003, "steps_per_batch": 4} (0.800); calib/fresh = {"lr": 0.003, "steps_per_batch": 4} (0.871); calib/joint = {"joint_batch": 0, "joint_epochs": 2, "lr": 0.001} (0.341); calib/knn = {"k": 15} (0.193); calib/mech-nolayout = {} (0.979); calib/replay = {"lr": 0.003, "replay_batch": 0, "steps_per_batch": 1} (0.683); calib/rex0 = {"lam_phi": 10.0, "lr": 0.003, "steps": 1} (0.210); calib/rexc = {"lam_phi": 10.0, "lr": 0.003, "steps": 4} (0.971); calib/ridge = {"lam": 10.0, "scale": 0.5} (0.223); calib/ridge_disc = {"gamma": 0.995, "lam": 0.1} (0.980); calib/v0p = {"D_rf": 256, "b0": 1e-06, "query_mode": "independent"} (0.216); calib/v1 = {"D_rf": 256, "b0": 1e-06, "query_mode": "stream"} (0.981)

## 4. Frozen Round-3 predictions: held / refuted / not testable

Every entry of `reviews/R5/predictions/PREDICTIONS_INDEX.json` (273, verbatim, by id). Readings and decision rules: `reviews/R5/prediction_rules.py` (written before any sealed result). Own-failure predictions, controls and bounds are marked by kind and are NOT successes of the design (ADV-FAIR). 'held (mean only)' = the mean satisfies the prediction but the 95% interval does not exclude the threshold.

| design | id | kind | verdict | evidence (mean [95% CI], n) | note |
|---|---|---|---|---|---|
| VCEN | P1.1 | claim-for-design | **not testable (no data yet)** | EB1/calib v0p family.low_energy_final_mean >= 0.9 → no data<br>EB1/calib v0p family.low_energy_unit_probe_mean >= 0.9 → no data | VCEN §5.0 rule (5 sealed seeds). |
| VCEN | P1.2 | claim-for-design | **not testable (no data yet)** | EB1/calib v0p family.ordinary_final_mean >= 0.99 → no data<br>EB1/calib v0p family.span_final >= 0.95 → no data<br>EB1/calib v0p forgetting_worst <= 0.02 → no data | VCEN §5.0 rule (5 sealed seeds). |
| VCEN | P1.3 | claim-for-design | **not testable (no data yet)** | exactly 1 version per slot in every seed: versions/slot []; in band 0/0 (need >= 5) → no data<br>EB1/calib v1 - v0p on family.span_final >= -0.01 → no data | VCEN §5.0 rule (5 sealed seeds). Refutation needs >= 2 versions AND a span loss > 0.01; both clauses are shown. |
| VCEN | P1.4 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B1 hard_noise preset (not in screening). |
| VCEN | P1.5 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires the Round-1 ICL arm (B-R1), not among the R5 arms; VCEN protocol says B-R1 is reported 'not run' if not ported, never substituted ( |
| VCEN | P2.1 | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; No-advantage equivalence band. Requires E-B2 (not in screening). |
| VCEN | P2.2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B2 (not in screening); V2 not built. |
| VCEN | P2.3 | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B2 (not in screening). |
| VCEN | P2.4 | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; No-advantage equivalence band. Requires E-B2 and the Round-1 H1 arm (neither in screening). |
| VCEN | P3.1 | claim-for-design | **not testable (no data yet)** | EB3/calib v0p_schema family.fresh_final_mean >= 0.93 → no data<br>EB3/calib v0p_schema family.boundary_final_mean >= 0.85 → no data<br>EB3/calib v0p_schema family.unseen_region_final_mean >= 0.55 → no data<br>EB3/calib v0p_schema family.novel_zero_shot >= 0.75 → no data | VCEN §5.0 rule (5 sealed seeds). Declared arm = schema-conditional V0+. |
| VCEN | P3.2 | claim-for-design | **not testable (no data yet)** | EB3/calib v0p_schema forgetting_worst <= 0.08 → no data<br>EB3/calib v0p_schema forgetting_mean <= 0.02 → no data<br>EB3/calib v0p_schema family.protected_minus_fresh_gap <= 0.04 → no data | VCEN §5.0 rule (5 sealed seeds). |
| VCEN | P3.3 | own-failure | **not testable (no data yet)** | EB3/calib /v0p - ridge/ on family.novel_zero_shot <= 0.05 → no data | VCEN §5.0 rule (5 sealed seeds). Own-failure. |
| VCEN | P3.4 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires rung V3 (not built in R5: only V0+ and V1). Counted by NW7. |
| VCEN | P3.5 | claim-for-design | **not testable (no data yet)** | EB3/calib /v1_schema - v0p_schema/ on family.fresh_final_mean <= 0.02 → no data<br>EB3/calib /v1_schema - v0p_schema/ on family.boundary_final_mean <= 0.02 → no data<br>EB3/calib /v1_schema - v0p_schema/ on family.novel_zero_shot <= 0.02 → no data | VCEN §5.0 rule (5 sealed seeds). Version-count clause not checked (n_versions is reported in the data). |
| VCEN | P3.6 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires the Round-1 H3 arm (not among R5 arms). |
| VCEN | P3.7 | null-effect-of-unbuilt-rung | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires V3 and V4 (not built; ADV-FAIR verdict: do not build V4–V6). |
| VCEN | P4.1 | claim-for-design | **not testable (no data yet)** | EB4/calib v1_schema final_mean >= 0.75 → no data<br>EB4/calib v1_schema family.novel_comp_mean >= 0.55 → no data<br>EB4/calib v1_schema forgetting_worst <= 0.1 → no data<br>EB4/calib v1_schema forgetting_mean <= 0.02 → no data | VCEN §5.0 rule (5 sealed seeds). Schema-conditional arm. |
| VCEN | P4.2 | own-failure | **not testable (no data yet)** | EB4/calib v1_schema family.novelslot_mean >= 0.2 → no data<br>EB4/calib v1_schema - v1_schema on family.novelslot_mean/family.novel_comp_mean <= -0.15 → no data | VCEN §5.0 rule (5 sealed seeds). Own-failure. |
| VCEN | P4.3 | claim-for-design | **not testable** |  | clause not measured; Requires schema-declared V1, version/route diagnostics, and private slot_mech_pairs for scoring only. |
| VCEN | P4.4 | claim-for-design | **not testable (no data yet)** | EB4/calib v1_schema - v0p_schema on final_mean >= 0.15 → no data | VCEN §5.0 rule (5 sealed seeds). ADV-FAIR O2: V0+ declared has no cue family, so this measures cue vs no cue. |
| VCEN | P4.5 | null-effect-of-unbuilt-rung | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires V2 (gated, not built in R5). |
| VCEN | P4.6 | claim-for-design | **not testable (no data yet)** | EB4/calib v1 final_mean >= 0.65 → no data<br>EB4/calib v1 family.novel_comp_mean >= 0.4 → no data | VCEN §5.0 rule (5 sealed seeds). |
| VCEN | P4.7 | control-or-bound | **not testable (no data yet)** | EB4/nocue v0p final_mean - Bayes <= 0.0 → no data<br>EB4/nocue v1 final_mean - Bayes <= 0.0 → no data<br>EB4/nocue v0p_schema final_mean - Bayes <= 0.0 → no data<br>EB4/nocue v1_schema final_mean - Bayes <= 0.0 → no data<br>EB4/nocue v0p - ridge on final_mean >= 0.0 → no data<br>EB4/nocue v1 - ridge on final_mean >= 0.0 → no data | VCEN §5.0 rule (5 sealed seeds). Control. |
| VCEN | P4.8 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires B-RP-L (not among R5 arms). Input to F2. |
| VCEN | P4.9 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires the X3 online arm (not among R5 arms). |
| VCEN | P5.1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B5 observable level (screening has history + indistinguishable only). |
| VCEN | P5.2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B5 noisy level. |
| VCEN | P5.3 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B5 missing level. |
| VCEN | P5.4 | own-failure | **not testable (no data yet)** | EB5/history v1 - replay on family.regime_final_mean <= 0.05 → no data | VCEN §5.0 rule (5 sealed seeds). Own-failure; declared-layout half not testable (no E-B5 layout). |
| VCEN | P5.5 | control-or-bound | **not testable (no data yet)** | EB5/indist v1 family.regime_final_mean - Bayes <= 0.0 → no data<br>EB5/indist v1 family.regime_final_mean - Bayes >= -0.05 → no data | VCEN §5.0 rule (5 sealed seeds). Leak-pair clause not evaluated. |
| VCEN | P5.6 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B5 noisy/missing levels and the Round-1 H3 router. |
| VCEN | P5.7 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B5 missing level and a stream-mode V1 variant. |
| VCEN | P6.1 | claim-for-design | **not testable (no data yet)** | EB6/calib v1 family.current_regime_final >= 0.9 → no data<br>EB6/calib v1 family.savings >= 0.6 → no data<br>EB6/calib v1 family.final_on_same_regime_old_phases >= 0.9 → no data | VCEN §5.0 rule (5 sealed seeds). 'stream mode' is a grid hyper-parameter (R5-DEC-2); the selected mode is reported. |
| VCEN | P6.2 | claim-for-design | **not testable (no data yet)** | 3 +- 1 versions per slot in >= 4/5 seeds: versions/slot []; in band 0/0 (need >= 4) → no data | VCEN §5.0 rule (5 sealed seeds). Re-identification-delay clause not measured. |
| VCEN | P6.3 | control-or-bound | **not testable (no data yet)** | EB6/calib v1 family.final_on_other_regimes <= 0.1 → no data | VCEN §5.0 rule (5 sealed seeds). |
| VCEN | P6.4 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B6 sparse preset. |
| VCEN | P6.5 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B6 long preset. |
| VCEN | P6.6 | null-effect-of-unbuilt-rung | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires V2 (gated, not built). |
| VCEN | P6.7 | claim-for-design | **not testable (no data yet)** | EB6/calib v1 - derpp on family.current_regime_final >= 0.1 → no data | VCEN §5.0 rule (5 sealed seeds). X3-online clause not testable (arm not run). |
| VCEN | P7.1 | claim-for-design | **not testable (no data yet)** | EB7/zero v1 family.phase1_final_mean >= 0.85 → no data<br>EB7/zero v1 family.phase2_final_mean <= 0.7 → no data | VCEN §5.0 rule (5 sealed seeds). |
| VCEN | P7.2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires V3 (ADV-FAIR allowed 'V3 only for E-B7' but PLAN lists V0+/V1 only). One of F1's five favoured tests (phase1 and phase2). |
| VCEN | P7.3 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires V3 mode B. |
| VCEN | P7.4 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires V3 mode C. |
| VCEN | P7.5 | null-effect-of-unbuilt-rung | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires V3 and V4. |
| VCEN | P7.6 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires V3 and the Round-1 X1 AEN arm. |
| VCEN | P8.1 | claim-for-design | **not testable (no data yet)** | EB8/h1000 v0p_schema final_mean >= 0.9 → no data<br>EB8/h1000 v0p_schema - v0p_schema on family.acq_late/family.acq_early >= -0.03 → no data<br>EB8/h1000 v0p_schema family.acq_new_mech >= 0.6 → no data<br>EB8/h1000 v0p_schema family.acq_novel >= 0.9 → no data<br>EB8/h1000 v0p_schema family.acq_minus_fresh_mean >= 0.3 → no data | VCEN §5.0 rule (5 sealed seeds). Declared tensor arm = v0p_schema (its D_rf' is the arm's default 64, not 128). |
| VCEN | P8.2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires h10000. |
| VCEN | P8.3 | claim-for-design | **not testable (no data yet)** | EB8/h1000 /v1_schema - v0p_schema/ on final_mean <= 0.01 → no data | VCEN §5.0 rule (5 sealed seeds). Version-count clause reported, not judged. |
| VCEN | P8.4 | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B12 long preset (base E-B8); screening E-B12 is base E-B4. Same as P12.5 first half. |
| VCEN | P8.5 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires V3. Counted by NW7. |
| VCEN | P8.6 | null-effect-of-unbuilt-rung | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires V3, V5, V6. |
| VCEN | P8.7 | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; No-advantage equivalence band. Requires the Round-1 H1-TPR arm. |
| VCEN | P9.1 | claim-for-design | **not testable (no data yet)** | EB9/calib v1_schema family.novel_zero_shot >= 0.55 → no data<br>EB9/calib v1_schema family.novel_dev_zero_shot >= 0.55 → no data<br>EB9/calib v1_schema diag_mean >= 0.85 → no data | VCEN §5.0 rule (5 sealed seeds). Declared arm. |
| VCEN | P9.2 | claim-for-design | **not testable (no data yet)** | EB9/calib v1_schema family.few_shot_cumulative >= 0.75 → no data<br>EB9/calib v1_schema - ridge on family.few_shot_cumulative/family.few_shot_fresh >= -0.1 → no data | VCEN §5.0 rule (5 sealed seeds). Arm unspecified in the row: read as the declared V1 of P9.1; the schema-free V1 is in the data. |
| VCEN | P9.3 | own-failure | **not testable (no data yet)** | EB9/calib v1_schema family.novelslot_zero_shot >= 0.25 → no data<br>EB9/calib v1_schema - v1_schema on family.novelslot_zero_shot/family.novel_zero_shot <= -0.1 → no data | VCEN §5.0 rule (5 sealed seeds). Own-failure; declared V1. |
| VCEN | P9.4 | claim-for-design | **not testable (no data yet)** | EB9/noctx v1_schema family.novel_zero_shot <= 0.4 → no data<br>EB9/noctx v1_schema family.few_shot_cumulative >= 0.65 → no data | VCEN §5.0 rule (5 sealed seeds). Declared V1. |
| VCEN | P9.5 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires the X3 online arm. |
| VCEN | P9.6 | null-effect-of-unbuilt-rung | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires V2. Metric not named in the row. |
| VCEN | P10.1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10. One of F1's five favoured tests (L5). |
| VCEN | P10.2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10 and V2. |
| VCEN | P10.3 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10 interactive. |
| VCEN | P10.4 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10 interactive and OA. |
| VCEN | P11.1 | claim-for-design | **not testable (no data yet)** | every VCEN screening cell bitwise after kill-and-restart: 0/0 cells violate → no data<br>EB4/calib v1 persistent_improvement_mean > 0.0 → no data | VCEN §5.0 rule (5 sealed seeds). E-B11 base = E-B4 calib (R5-SCREEN-EB4); revision preset not run. |
| VCEN | P11.2 | claim-for-design | **not testable** |  | clause not measured; Requires a canonical-arithmetic mode and runs at 1 and 2 threads (EVAL-P5 lane is 1 thread). |
| VCEN | P11.3 | claim-for-design | **not testable** |  | clause not measured; Requires an evaluator retrieval-disable switch. |
| VCEN | P11.4 | claim-for-design | **not testable** |  | clause not measured; Requires a tamper-injection harness over sealed snapshots/registry/closure. Also F5. |
| VCEN | P12.1 | claim-for-design | **not testable** |  | clause not measured; Screening budgets 64 KiB / 256 KiB / 1 MiB cover 2 of the 3 'larger' budgets (4 MB absent); screening E-B12 uses a longer E-B4 stream than c |
| VCEN | P12.2 | own-failure | **not testable (no data yet)** | EB12 unsized v0p → no data<br>EB12 unsized v1 → no data | VCEN §5.0 rule (5 sealed seeds). Own-failure ('most uncomfortable prediction'); VCEN has no byte rule, so one unsized point per arm. |
| VCEN | P12.3 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires B-RP-L. |
| VCEN | P12.4 | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B12 capacity preset (base E-B2). |
| VCEN | P12.5 | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B12 long preset (base E-B8). 4 MB half is a claim. |
| VCEN | NW1 | null-effect-of-unbuilt-rung | **not testable** |  | outside the screening set or needs an unbuilt arm; Refutation column is the table's 'what would rescue the rung'. Where tested: P4.5, P6.6, P9.6, P5.4. Requires V2. |
| VCEN | NW2 | null-effect-of-unbuilt-rung | **not testable** |  | outside the screening set or needs an unbuilt arm; Where tested: P3.7, P7.5. Requires V3, V4. |
| VCEN | NW2b | null-effect-of-unbuilt-rung | **not testable** |  | outside the screening set or needs an unbuilt arm; Where tested: E-B3, E-B7 (arm "V3+RR"). Requires V3+RR and V4. |
| VCEN | NW3 | null-effect-of-unbuilt-rung | **not testable** |  | outside the screening set or needs an unbuilt arm; Where tested: all V5 runs. Requires V5. |
| VCEN | NW4 | null-effect-of-unbuilt-rung | **not testable** |  | outside the screening set or needs an unbuilt arm; Where tested: P8.6. Requires V5, V6. |
| VCEN | NW5 | claim-for-design | **not testable** |  | clause not measured; Where tested: P1.1, P3.1, P8.1. Only V0 (B-RF), V0+ and V1 rung gains are available in R5; P3.1/P8.1 use the declared arm. |
| VCEN | NW6 | claim-for-design | **not testable** |  | clause not measured; Where tested: 'P4.4 etc.'. V2 − V1 not available (V2 not built); E-B5 level unstated (screening has history only). Requires V0+ runs on E-B4 |
| VCEN | NW7 | null-effect-of-unbuilt-rung | **not testable** |  | outside the screening set or needs an unbuilt arm; Where tested: P7.2, P3.4, P8.5. Requires V2 and V3. |
| VCEN | F1 | claim-for-design | **not testable** |  | clause not measured; Whole-design falsifier; the implied prediction is that the condition does not occur. Only P4.1, P6.1, P9.1 are in screening (P7.2 needs V3;  |
| VCEN | F2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires B-RP-L. The implied prediction is that the condition does not occur. |
| VCEN | F3 | claim-for-design | **not testable (no data yet)** | EB1/calib v1 - v0p on final_mean >= -0.02 → no data<br>EB3/calib v1 - v0p on final_mean >= -0.02 → no data<br>EB8/h1000 v1 - v0p on final_mean >= -0.02 → no data | VCEN §5.0 rule (5 sealed seeds). F3 is triggered (i.e. this row refuted) when V1 - V0+ lies entirely below -0.02 on a family; E-B2 not run. |
| VCEN | F4 | control-or-bound | **not testable (no data yet)** | EB4/nocue v0p final_mean - Bayes <= 0.0 → no data<br>EB4/nocue v1 final_mean - Bayes <= 0.0 → no data<br>EB4/nocue v0p_schema final_mean - Bayes <= 0.0 → no data<br>EB4/nocue v1_schema final_mean - Bayes <= 0.0 → no data<br>EB5/indist v0p family.regime_final_mean - Bayes <= 0.0 → no data<br>EB5/indist v1 family.regime_final_mean - Bayes <= 0.0 → no data | VCEN §5.0 rule (5 sealed seeds). Read as 'no leak': refuted when an arm's mean exceeds Bayes by more than the half-width. |
| VCEN | F5 | claim-for-design | **not testable (no data yet)** | no integrity violation of the declared protected units at any row: 0/0 cells violate → no data | Tamper trials (P11.4) not run in screening; only the per-row recomputed digests. |
| VCEN | VCEN-5.15-1 | claim-for-design | **not testable (no data yet)** | EB1/calib v0p Level-3 forgetting checks → no data | VCEN §5.0 rule (5 sealed seeds). Best rung on E-B1 read as V0+. |
| VCEN | VCEN-5.15-2 | own-failure | **not testable (no data yet)** | EB3/calib v1 Level-3 forgetting checks → no data<br>EB4/calib v1 Level-3 forgetting checks → no data<br>EB9/calib v1 Level-3 forgetting checks → no data | VCEN §5.0 rule (5 sealed seeds). Best rung read as V1 (schema-free). |
| REX | P1a | claim-for-design | **not testable (no data yet)** | EB1/calib rex0 family.low_energy_final_mean: 0/0 seeds violate (refuted at >= 2) → no data<br>EB1/calib rex0 family.span_final >= 0.999 → no data | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. Seed count read as >= 2 of 5. |
| REX | P1b | claim-for-design | **not testable (no data yet)** | EB1/calib rex0 - replay on family.low_energy_final_mean >= 0.9 → no data<br>EB1/calib rex0 - derpp on family.low_energy_final_mean >= 0.9 → no data<br>EB1/calib replay family.low_energy_final_mean < 0.5 → no data<br>EB1/calib derpp family.low_energy_final_mean < 0.5 → no data | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. |
| REX | P1c | claim-for-design | **not testable (no data yet)** | EB1/calib rex0 - v0p on family.span_final >= -0.005 → no data<br>EB1/calib rex0 - v0p on family.ordinary_final_mean >= -0.005 → no data | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. 'exact analytic learner' read as VCEN V0+ schema-free (V0 = RF ridge is byte-matched, not exact min-norm); only the 'does not lose' side is checked, as in the refutation. |
| REX | P2a | control-or-bound | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B2. |
| REX | P2b | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B2 (kNN and hash map baselines exist, but E-B2 is not in screening). |
| REX | P3a | claim-for-design | **not testable (no data yet)** | EB3/calib rex0 family.protected_minus_fresh_gap <= 0.05 → no data | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. |
| REX | P3b | claim-for-design | **not testable (no data yet)** | EB3/calib rex0 family.fresh_final_mean >= 0.75 → no data<br>EB3/calib rex0 - replay on family.fresh_final_mean >= 0.2 → no data | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. |
| REX | P3c | claim-for-design | **not testable (no data yet)** | EB3/calib /rex0 - ridge/ on family.fresh_final_mean <= 0.1 → no data<br>EB3/calib /rex0 - ridge/ on family.boundary_final_mean <= 0.1 → no data<br>EB3/calib /rex0 - ridge/ on family.unseen_region_final_mean <= 0.1 → no data | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. |
| REX | P3d | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; None of the exact-protection arms is in R5 (VCEN V4 not built). |
| REX | P3e | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires a REX variant with a declared protected set P (not among R5 arms). |
| REX | P4a | claim-for-design | **not testable (no data yet)** | EB4/calib rex0 - max:replay,ridge on family.trained_final_mean >= -0.02 → no data<br>EB4/calib rex0 family.trained_final_mean - Bayes <= -0.1 → no data | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. |
| REX | P4b | own-failure | **not testable (no data yet)** | EB4/calib rex0 family.novelslot_mean < 0.3 → no data<br>EB4/calib rex0 family.novel_comp_mean < 0.3 → no data | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. Own-failure prediction. |
| REX | P4c | about-other-design | **not testable** |  | design not built in R5 (proxy only); VMWM not built and VCEN V2 not built; RES-E mech learner is the R5 mechanism-first representative (PLAN.md), so only a proxy test is possibl |
| REX | P4d | claim-for-design | **not testable (no data yet)** | EB4/calib rex0/replay on forgetting_mean <= 0.5 → no data | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. |
| REX | P5a | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B5 observable/noisy levels. |
| REX | P5b | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B5 missing level. |
| REX | P5c | own-failure | **not testable (no data yet)** | EB5/history rex0 - replay on family.regime_final_mean >= -0.05 → no data<br>EB5/history rex0 family.regime_final_mean - Bayes <= -0.25 → no data | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. Own-failure. |
| REX | P5d | own-failure | **not testable (no data yet)** | EB5/history rexc - rex0 on family.regime_final_mean <= 0.02 → no data | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. Only the 'history' level is screened (not 'missing'). |
| REX | P5e | control-or-bound | **not testable (no data yet)** | EB5/indist rex0 family.regime_final_mean - Bayes <= 0.02 → no data<br>EB5/indist rexc family.regime_final_mean - Bayes <= 0.02 → no data<br>EB5/indist rex0 family.regime_final_mean - Bayes >= -0.05 → no data | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. Control. |
| REX | P5f | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B5 noisy/missing levels and an uncertainty-scoring hook. |
| REX | P6a | own-failure | **refuted** | EB6/calib rex0 family.mean_over_phase_ends < 0.6 → no data<br>EB6/calib replay family.mean_over_phase_ends >= 0.7: 0.623 n=1 → refuted (n<2) | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. Own-failure. |
| REX | P6b | claim-for-design | **not testable (no data yet)** | EB6/calib rexc family.mean_over_phase_ends >= 0.8 → no data<br>EB6/calib rexc - replay on family.mean_over_phase_ends >= 0.05 → no data | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. |
| REX | P6c | claim-for-design | **not testable (no data yet)** | EB6/calib rexc family.savings >= 0.4 → no data | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. Re-activation-within-3-events clause not measured by the evaluator (partial). |
| REX | P6d | claim-for-design | **not testable (no data yet)** | EB6/calib max:v1,mech-nolayout - rexc on family.savings <= 0.15 → no data | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. 'versioned-mechanism learners' = VCEN V1 and RES-E mech (per-seed best); 'long' preset not run. |
| REX | P6e | claim-for-design | **not testable (no data yet)** | EB3/calib rexc res_final.contexts: 0/0 seeds violate (refuted at >= 2) → no data<br>EB4/calib rexc res_final.contexts: 0/0 seeds violate (refuted at >= 2) → no data<br>EB8/h1000 rexc res_final.contexts: 0/0 seeds violate (refuted at >= 2) → no data | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. False-spawn half only (E-B6 sparse not run); 'spawns <= 1 context' read as final contexts <= 2; >= 3 of 10 seeds read as >= 2 of 5. |
| REX | P7a | claim-for-design | **not testable (no data yet)** | EB7/zero rex0 family.phase2_final_mean >= 0.75 → no data<br>EB7/zero rex0 family.shell_final >= 0.75 → no data | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. |
| REX | P7b | claim-for-design | **not testable (no data yet)** | EB7/zero rex0 - replay on family.phase1_final_mean >= 0.3 → no data<br>EB7/zero rex0 - ridge on family.phase1_final_mean >= 0.2 → no data<br>EB7/zero rex0 family.phase1_final_mean < 0.9 → no data | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. |
| REX | P7c | about-other-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires VCEN V3/V4 (not built). CRISP-lite (gated features) is the nearest R5 arm but is not the named comparator. |
| REX | P8a | claim-for-design | **not testable (no data yet)** | EB8/h1000 rex0 - replay on final_mean >= -0.02 → no data | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. Only the replay clause applies at h1000 (the ridge + 0.15 clause is stated for h10000). |
| REX | P8b | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires h10000. Refutation also switches on the plasticity intervention (§1.3 step 7). |
| REX | P8c | own-failure | **not testable (no data yet)** | EB8/h1000 rex0 - replay on diag_mean <= 0.0 → no data<br>EB8/h1000 rex0 - replay on diag_mean >= -0.15 → no data<br>EB8/h1000 rex0 - replay on family.acq_new_mech <= -0.05 → no data<br>EB8/h1000 rex0/replay on forgetting_mean <= 0.5 → no data | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. Own-failure (lag) row. |
| REX | P8d | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires h100 and h10000. |
| REX | P8e | claim-for-design | **not testable (no data yet)** | EB8/h1000 rex0 diag_minus_fresh_mean > 0.0 → no data | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. 'fresh' = the evaluator's fresh REX trained on the same segment. |
| REX | P9a | own-failure | **not testable (no data yet)** | EB9/calib rex0 family.novel_sealed_zero_shot <= 0.5 → no data | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. MECH clause evaluated separately in the report (conditional on MECH >= 0.8). |
| REX | P9b | own-failure | **not testable (no data yet)** | EB9/calib rex0 - rex0 on family.few_shot_cumulative/family.few_shot_fresh < 0.0 → no data | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. Own-failure; 'fresh' = fresh REX on the same adaptation events. |
| REX | P9c | claim-for-design | **not testable (no data yet)** | EB9/calib /rex0 - replay/ on family.unseen_region_mean <= 0.05 → no data | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. |
| REX | P10a | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10. |
| REX | P10b | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10 interactive. |
| REX | P10c | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10 interactive. |
| REX | P11a | claim-for-design | **not testable (no data yet)** | every rex0/rexc screening cell bitwise after kill-and-restart (mid + final): 0/0 cells violate → no data | Restart points = the evaluator's mid and final rows (E-B11 protocol) on every screening family. |
| REX | P12a | claim-for-design | **not testable (no data yet)** | EB12/256K rex0 - replay on final_mean >= -0.02 → no data<br>EB12/1M rex0 - replay on final_mean >= -0.02 → no data<br>EB12/256K rex0 - ridge on final_mean >= 0.05 → no data<br>EB12/1M rex0 - ridge on final_mean >= 0.05 → no data | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. 4 MiB not run; dominance clause not evaluated; CI reading (ADV-FAIR asked to fix it). |
| REX | P12b | own-failure | **not testable (no data yet)** | EB12/64K rex0 - replay on final_mean < 0.0 → no data | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. 16 KiB not run. |
| REX | P12c | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B12 long preset (base E-B8). |
| REX | P12d | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B12 capacity preset (base E-B2). |
| REX | PX1 | claim-for-design | **not testable (no data yet)** | EB3/calib rex0 - replay on final_mean >= -0.02 → no data<br>EB4/calib rex0 - replay on final_mean >= -0.02 → no data<br>EB8/h1000 rex0 - replay on final_mean >= -0.02 → no data | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. REX-v0 (frozen) clause not run. |
| REX | PX2 | null-effect-of-unbuilt-rung | **not testable** |  | outside the screening set or needs an unbuilt arm; Ablation arm not among R5 arms. |
| REX | PX3 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Ablation arms not among R5 arms. |
| REX | REX-5-1 | claim-for-design | **not testable (no data yet)** | EB1/calib rex0 Level-3 forgetting checks → no data | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. E-B8 h100 not run. |
| REX | REX-5-2 | own-failure | **not testable (no data yet)** | EB3/calib rex0 Level-3 forgetting checks → no data<br>EB4/calib rex0 Level-3 forgetting checks → no data<br>EB7/zero rex0 Level-3 forgetting checks → no data | REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional. E-B8 h10000 not run. |
| REX | REX-7.2-1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Id invented (§7.2, outside §5). To be run by REHAB-A/B, not EVAL-P5. |
| REX | REX-7.2-2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Id invented (§7.2 pre-registered CAM comparison). Outside E-B; run by REHAB-A/B. |
| REX | REX-7.2-3 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Id invented. Outside E-B; run by REHAB-A/B. |
| REX | REX-7.2-4 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Id invented. Outside E-B; run by REHAB-A/B. |
| CRISP | A7.1 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); SUPERSEDED before data by the pre-run amendment (PREDICTIONS.md:47-56) into A7.1-banded / A7.1-sealed. §A = dev-seed feasibility prediction  |
| CRISP | A7.1-banded | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Statement line is shared with A7.4-banded ('A7.1-banded / A7.4-banded:'). Refutation inferred from A7.1's 'any seed > 0.005'. Dev-seed feasi |
| CRISP | A7.1-sealed | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Statement shared with A7.4-sealed. Refutation taken from A7.1 (line 33). Designer verdict at reviews/R3/SYN-WILD/DESIGN.md:396. |
| CRISP | A7.2 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Dev-seed feasibility prediction (CRISP-0); verdict at reviews/R3/SYN-WILD/DESIGN.md:398. |
| CRISP | A7.3 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Dev-seed feasibility prediction; verdict at reviews/R3/SYN-WILD/DESIGN.md:399. |
| CRISP | A7.4 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); SUPERSEDED before data by A7.4-banded / A7.4-sealed (PREDICTIONS.md:47-56). Dev-seed prediction; verdict at reviews/R3/SYN-WILD/DESIGN.md:40 |
| CRISP | A7.4-banded | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Amendment says 'nothing else changes', so A7.4's phase2 >= 0.70 clause is assumed to carry over (interpretation). Statement line shared with |
| CRISP | A7.4-sealed | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Phase2 clause carried over from A7.4 (interpretation). Statement line shared with A7.1-sealed. |
| CRISP | A7.5 | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; Ablation predicted to fail (attributes plasticity to growth). W1 arm not in R5. Verdict at reviews/R3/SYN-WILD/DESIGN.md:401. |
| CRISP | A7.6 | about-other-design | **not testable** |  | clause not measured; Testable with the exact RF ridge baseline configured at D = 1,536, λ = 10. Verdict at reviews/R3/SYN-WILD/DESIGN.md:402. |
| CRISP | A3.1 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Uses the tensor family e ⊗ ReLU-RF(x) (declared-structure-like). Verdict at reviews/R3/SYN-WILD/DESIGN.md:403. |
| CRISP | A3.2 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Verdict at reviews/R3/SYN-WILD/DESIGN.md:404. |
| CRISP | A3.3 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Verdict at reviews/R3/SYN-WILD/DESIGN.md:405. |
| CRISP | A3.4 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Verdict at reviews/R3/SYN-WILD/DESIGN.md:406. |
| CRISP | A3.5 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Verdict at reviews/R3/SYN-WILD/DESIGN.md:407. |
| CRISP | A3.6 | claim-for-design | **not testable (no data yet)** | EB3/calib crisp-design bc2_coverage >= 0.95 → no data | Judged on IMPL-B's `crisp-design` = CRISP-0c sealed (seal_revert) WITH the Round-4 changes (inflated exclusion boxes, cover tau, split calibration, band floors, max_local 24): a proxy of the frozen operator, not the operator itself; 5 sealed seeds. Bitwise clause read as final vs just-learned outputs on the sealed split (stricter than end-of-phase-1 vs end-of-run). Sealed instead of dev_anchor inputs; CRISP-0 W2 proxied by CRISP-lite. |
| CRISP | A3.7 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Verdict at reviews/R3/SYN-WILD/DESIGN.md:409. |
| CRISP | B1.1 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Only CRISP-lite (RES-G gated features + CRISP region gate) is planned in R5, and only if ADV-EMP does not reject it; it is not W2–W4. Dead z |
| CRISP | B2.1 | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B2. |
| CRISP | B3.1 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); E-B3 calib in screening (full preset not). Uses the evidence-selected tensor family (descriptor-dependent; the descriptor='none' control is  |
| CRISP | B3.2 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Designer flags it among the predictions most likely to be refuted (reviews/R3/SYN-WILD/DESIGN.md:314-319). |
| CRISP | B4.1 | conditional | **not testable** |  | design not built in R5 (proxy only); Conditional on a slot-tied ψ(κ) ⊗ φ(x_j) family being in the registry and selected by evidence (needs the E-B4 slot layout). |
| CRISP | B4.2 | control-or-bound | **not testable** |  | design not built in R5 (proxy only); Applies to all learners; for CRISP itself only CRISP-lite. |
| CRISP | B5.1 | own-failure | **not testable** |  | design not built in R5 (proxy only); No-advantage half plus a leak-control half. |
| CRISP | B6.1 | own-failure | **not testable** |  | design not built in R5 (proxy only); W2 half is a declared failure; W5 half is a claim for an unbuilt rung (W5 not in R5). |
| CRISP | B7.1 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Headline CRISP claim; designer reports the acquisition half failed with CRISP-0 (reviews/R3/SYN-WILD/DESIGN.md:314-316). The R4 'gap' E-B7 v |
| CRISP | B7.2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires W3 (dormant reservoir statistics), not in R5. |
| CRISP | B8.1 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); h1000 in screening; h10000 not. |
| CRISP | B8.2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires h100 and h10000. |
| CRISP | B9.1 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Needs the E-B9 few-shot protocol. |
| CRISP | B10.1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10. |
| CRISP | B11.1 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Tamper half requires a tamper-injection harness. |
| CRISP | B12.1 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Screening budgets 64 KiB / 256 KiB / 1 MiB (longer E-B4 stream). ≤ 64 KB clause is a declared loss. |
| CRISP | BC.1 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Needs region/certificate diagnostics from the learner. |
| CRISP | BC.2 | claim-for-design | **not testable (no data yet)** | EB3/calib crisp-design bc2_coverage >= 0.95 → no data<br>EB7/zero crisp-design bc2_coverage >= 0.95 → no data | Judged on IMPL-B's `crisp-design` = CRISP-0c sealed (seal_revert) WITH the Round-4 changes (inflated exclusion boxes, cover tau, split calibration, band floors, max_local 24): a proxy of the frozen operator, not the operator itself; 5 sealed seeds. Bitwise clause read as final vs just-learned outputs on the sealed split (stricter than end-of-phase-1 vs end-of-run). Coverage = mean over trained capabilities of the fraction of their sealed inputs with a box certificate (grade > 0) at the final row (R5-DEC-6 probe); E-B8 not run for CRISP (R5-DEC-7). |
| CRISP | BC.3 | claim-for-design | **not testable** |  | design not built in R5 (proxy only);  |
| CRISP | C7.1 | claim-for-design | **not testable (no data yet)** | EB7/zero crisp-design family.phase1_forgetting_max: 0/0 seeds violate (refuted at >= 1) → no data | Judged on IMPL-B's `crisp-design` = CRISP-0c sealed (seal_revert) WITH the Round-4 changes (inflated exclusion boxes, cover tau, split calibration, band floors, max_local 24): a proxy of the frozen operator, not the operator itself; 5 sealed seeds. Bitwise clause read as final vs just-learned outputs on the sealed split (stricter than end-of-phase-1 vs end-of-run). Sealed mode only (no banded arm built). |
| CRISP | C7.2 | claim-for-design | **not testable (no data yet)** | EB7/zero crisp-design family.phase1_bitwise_frac: 0/0 seeds violate (refuted at >= 1) → no data | Judged on IMPL-B's `crisp-design` = CRISP-0c sealed (seal_revert) WITH the Round-4 changes (inflated exclusion boxes, cover tau, split calibration, band floors, max_local 24): a proxy of the frozen operator, not the operator itself; 5 sealed seeds. Bitwise clause read as final vs just-learned outputs on the sealed split (stricter than end-of-phase-1 vs end-of-run). |
| CRISP | C7.3 | claim-for-design | **not testable (no data yet)** | EB7/zero crisp-design family.phase2_final_mean >= 0.6 → no data<br>EB7/zero crisp-design family.shell_final >= 0.55 → no data | Judged on IMPL-B's `crisp-design` = CRISP-0c sealed (seal_revert) WITH the Round-4 changes (inflated exclusion boxes, cover tau, split calibration, band floors, max_local 24): a proxy of the frozen operator, not the operator itself; 5 sealed seeds. Bitwise clause read as final vs just-learned outputs on the sealed split (stricter than end-of-phase-1 vs end-of-run). Sealed mode only. |
| CRISP | C7.4 | claim-for-design | **not testable (no data yet)** | EB7/zero crisp-design bytes_max: 0/0 seeds violate (refuted at >= 1) → no data | Judged on IMPL-B's `crisp-design` = CRISP-0c sealed (seal_revert) WITH the Round-4 changes (inflated exclusion boxes, cover tau, split calibration, band floors, max_local 24): a proxy of the frozen operator, not the operator itself; 5 sealed seeds. Bitwise clause read as final vs just-learned outputs on the sealed split (stricter than end-of-phase-1 vs end-of-run). Block-count clauses not measured by the evaluator (bytes clause only). |
| CRISP | C7.5 | claim-for-design | **not testable (no data yet)** | EB7/zero crisp-design family.phase1_bitwise_frac: 0/0 seeds violate (refuted at >= 1) → no data<br>EB7/zero crisp-design family.phase1_forgetting_max: 0/0 seeds violate (refuted at >= 1) → no data<br>EB7/zero crisp-design family.phase2_final_mean >= 0.6 → no data | Judged on IMPL-B's `crisp-design` = CRISP-0c sealed (seal_revert) WITH the Round-4 changes (inflated exclusion boxes, cover tau, split calibration, band floors, max_local 24): a proxy of the frozen operator, not the operator itself; 5 sealed seeds. Bitwise clause read as final vs just-learned outputs on the sealed split (stricter than end-of-phase-1 vs end-of-run). |
| VMWM | P-B4-1 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); VMWM is not implemented in R5; RES-E mech learner is the mechanism-first proxy (PLAN.md). §15 level 2-3 per section header (layout public).  |
| VMWM | P-B4-2 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Proxy: RES-E mech. |
| VMWM | P-B4-3 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); B-X3 half requires X3 (not in R5). Proxy: RES-E mech with public x_layout (typed). Used by kill criterion VMWM-8-3. |
| VMWM | P-B4-4 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Needs template/version diagnostics; RES-E mech reports versions per output, not VMWM templates. |
| VMWM | P-B4-5 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Proxy: RES-E mech. |
| VMWM | P-B4-6 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Needs the evaluator routing diagnostic (RES-E mech supports route()). |
| VMWM | P-B4-7 | control-or-bound | **not testable** |  | design not built in R5 (proxy only); Leak control. |
| VMWM | P-B4-8 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B4 hard_cue preset. |
| VMWM | P-B5-1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; §15 analogue L2-3. Requires E-B5 observable. |
| VMWM | P-B5-2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; §15 analogue L3. Requires E-B5 noisy. |
| VMWM | P-B5-3 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; §15 analogue L4. Requires E-B5 missing. |
| VMWM | P-B5-4 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); §15 analogue L4 (regime only from action-outcome evidence). Proxy: RES-E mech on E-B5 history. B-MLP-H not in R5. |
| VMWM | P-B5-5 | control-or-bound | **not testable** |  | design not built in R5 (proxy only); Control (Thm R1). Proxy: RES-E mech. |
| VMWM | P-B5-6 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); History half only; needs a version-posterior diagnostic. |
| VMWM | P-B6-1 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Proxy: RES-E mech. |
| VMWM | P-B6-2 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); B-X3 half requires X3. Savings definition differs from RES-E's H-EB6-1 (AUC of first 10 events). |
| VMWM | P-B6-3 | claim-for-design | **not testable** |  | design not built in R5 (proxy only);  |
| VMWM | P-B6-4 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); B-X3 half requires X3. |
| VMWM | P-B6-5 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Needs routing diagnostics over time. |
| VMWM | P-B6-6 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B6 sparse. |
| VMWM | P-B6-7 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B6 long. |
| VMWM | P-B9-1 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); §15 level 3 (codes). |
| VMWM | P-B9-2 | claim-for-design | **not testable** |  | design not built in R5 (proxy only);  |
| VMWM | P-B9-3 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Per-variable half is conditional on an alignment anchor existing. Used by kill criterion VMWM-8-3. |
| VMWM | P-B9-4 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Needs the E-B9 few-shot protocol and a fresh copy of the learner. |
| VMWM | P-B9-5 | claim-for-design | **not testable** |  | design not built in R5 (proxy only);  |
| VMWM | P-B9-6 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); no_context half in screening (codes preset not); its zero-shot part is a descriptor-removed control; the only refutation clause concerns cod |
| VMWM | P-B9-O | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B9 observational preset. |
| VMWM | P-B9-7 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires an E-B9 configuration with library size M = 8 and template diagnostics. |
| VMWM | P-B10-1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10. |
| VMWM | P-B10-2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10. |
| VMWM | P-B10-3 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10. |
| VMWM | P-B10-4 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10. |
| VMWM | P-B10-5 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10. |
| VMWM | P-B10-E | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10 and do-data. |
| VMWM | P-B10-V | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10. |
| VMWM | P-B10-6 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10 interactive. |
| VMWM | P-B10-7 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10 interactive. |
| VMWM | P-B10-8 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10 interactive. |
| VMWM | P-B10-9 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10 interactive. |
| VMWM | P-B10-10 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10 interactive. |
| VMWM | P-B10-11 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10 interactive. Used by kill criterion VMWM-8-5. |
| VMWM | P-B10-R | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10. |
| VMWM | P-B10-P | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10 interactive. |
| VMWM | P-B8-1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; RES-E mech is not scheduled on E-B8 in R5 (EVAL-P5_PROGRESS.md). Refutation only at h10000. Used by kill criterion VMWM-8-4. |
| VMWM | P-B8-2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; RES-E mech not scheduled on E-B8. |
| VMWM | P-B1-1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; RES-E mech not scheduled on E-B1. |
| VMWM | P-B2-1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B2. Recall half is a no-advantage statement. |
| VMWM | P-B3-1 | own-failure | **not testable** |  | outside the screening set or needs an unbuilt arm; No-advantage band. RES-E mech not scheduled on E-B3. |
| VMWM | P-B7-1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; RES-E mech not scheduled on E-B7; refutation clause covers phase 1 only. |
| VMWM | P-B7-2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires VMWM and its ablation. |
| VMWM | P-B11-1 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); E-B11 runs for every arm; RES-E mech is the proxy. |
| VMWM | P-B12-1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; RES-E mech not scheduled on E-B12. ≤ 64 KiB clause is a declared loss. Related kill criterion VMWM-8-6. |
| VMWM | P-S-1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Not an E-B family. |
| VMWM | P-R-1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Not an E-B family. |
| VMWM | VMWM-5.7-1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Id invented (§5.7 table, row 'L1'; k = level number). 'how / where' cell: 'closure digests + copy-on-write, evaluator-recomputed (`integrity |
| VMWM | VMWM-5.7-2 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Id invented (§5.7, row L2). Needs a batch-refit equality check. |
| VMWM | VMWM-5.7-3 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Id invented (§5.7, row L3; targeted 'conditional'). The indistinguishable half is a control. |
| VMWM | VMWM-5.7-4 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Id invented (§5.7, row L4). Aggregate of row predictions; E-B10 part not in screening. |
| VMWM | VMWM-5.7-5 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Id invented (§5.7, row L5). E-B8 part not in screening for the proxy. |
| VMWM | VMWM-5.7-7 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Id invented (§5.7, row L7). L6 row ('later (§7)', expected verdict '—') not indexed. E-B8 h10000 not in screening. |
| VMWM | P-CD-1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Feasibility-check prediction (no refutation column); designer scored it at reviews/R3/SYN-MECH/DESIGN.md:731. Not an E-B family. |
| VMWM | P-CD-2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Scored at reviews/R3/SYN-MECH/DESIGN.md:732. Kill criterion VMWM-8-1 depends on it. |
| VMWM | P-CD-3 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Scored at reviews/R3/SYN-MECH/DESIGN.md:733. Kill criterion VMWM-8-1. |
| VMWM | P-CD-4 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Scored at reviews/R3/SYN-MECH/DESIGN.md:734. |
| VMWM | P-CD-5 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Scored at reviews/R3/SYN-MECH/DESIGN.md:735; amendment A3 (DESIGN.md:770-772). |
| VMWM | P-CD-6 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Scored at reviews/R3/SYN-MECH/DESIGN.md:736. |
| VMWM | VMWM-8-1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Id invented (§8 'What would kill this design', item 1). Implied prediction: the kill condition does not occur. |
| VMWM | VMWM-8-2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Id invented (§8 item 2). Requires B-MLP-H and E-B10. |
| VMWM | VMWM-8-3 | claim-for-design | **not testable** |  | design not built in R5 (proxy only); Id invented (§8 item 3). Proxy: RES-E mech (with and without public x_layout). |
| VMWM | VMWM-8-4 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Id invented (§8 item 4). Requires h10000. |
| VMWM | VMWM-8-5 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Id invented (§8 item 5). Requires E-B10. |
| VMWM | VMWM-8-6 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Id invented (§8 item 6). RES-E mech not scheduled on E-B12. |
| RES-E-MECH | H-CAL1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Dev prediction (RES-E, not a Round-3 designer); hypothesis on sealed seeds. Dev verdict row: results/RES-E/REPORT.md:56. Synthetic CAL scena |
| RES-E-MECH | H-CAL2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Dev verdict row: results/RES-E/REPORT.md:57. |
| RES-E-MECH | H-CAL3 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Dev verdict row: results/RES-E/REPORT.md:58. |
| RES-E-MECH | H-EB6-1 | claim-for-design | **not testable (no data yet)** | EB6/calib mech-nolayout family.savings > 0.3 → no data<br>EB6/calib mech-nolayout - max:ridge,ridge_disc,replay on family.savings > 0.0 → no data | RES-E seed-mean rule (its manifests: dev means); 5 sealed seeds. 'long' preset not run; savings uses BENCH's prequential definition (RES-E used curve AUC). |
| RES-E-MECH | H-EB6-2 | claim-for-design | **not testable** |  | clause not measured; calib only in screening. Needs version diagnostics and private regime labels for scoring. Dev verdict row: results/RES-E/REPORT.md:60. |
| RES-E-MECH | H-EB6-3 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; calib_t is not a bench preset; X3 not in R5. Dev verdict row: results/RES-E/REPORT.md:61. |
| RES-E-MECH | H-EB6-4 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B6 cued preset. Dev verdict row: results/RES-E/REPORT.md:62. |
| RES-E-MECH | H-EB4-1 | claim-for-design | **not testable (no data yet)** | EB4/calib mech-layout family.trained_final_mean - Bayes >= -0.05 → no data<br>EB4/calib mech-layout - mech-layout on family.novel_comp_mean/bayes_novel_mean >= -0.05 → no data | RES-E seed-mean rule (its manifests: dev means); 5 sealed seeds. Module-count clause not measured. |
| RES-E-MECH | H-EB4-2 | claim-for-design | **not testable (no data yet)** | EB4/calib mech-layout - max:ridge,replay on family.novelslot_mean >= 0.3 → no data | RES-E seed-mean rule (its manifests: dev means); 5 sealed seeds. |
| RES-E-MECH | H-EB4-3 | own-failure | **not testable (no data yet)** | EB4/calib mech-nolayout family.novelslot_mean < 0.3 → no data | RES-E seed-mean rule (its manifests: dev means); 5 sealed seeds. The dev arm used cue blocks as ctx chunks; the R5 layout-free arm has no layout at all. |
| RES-E-MECH | H-EB4-4 | control-or-bound | **not testable (no data yet)** | EB4/nocue replay final_mean - Bayes <= 0.02 → no data<br>EB4/nocue derpp final_mean - Bayes <= 0.02 → no data<br>EB4/nocue ridge final_mean - Bayes <= 0.02 → no data<br>EB4/nocue ridge_disc final_mean - Bayes <= 0.02 → no data<br>EB4/nocue knn final_mean - Bayes <= 0.02 → no data<br>EB4/nocue mech-layout final_mean - Bayes <= 0.02 → no data<br>EB4/nocue mech-nolayout final_mean - Bayes <= 0.02 → no data<br>EB4/nocue rex0 final_mean - Bayes <= 0.02 → no data<br>EB4/nocue rexc final_mean - Bayes <= 0.02 → no data<br>EB4/nocue v0p final_mean - Bayes <= 0.02 → no data<br>EB4/nocue v1 final_mean - Bayes <= 0.02 → no data | RES-E seed-mean rule (its manifests: dev means); 5 sealed seeds. Control over every arm. |
| RES-E-MECH | H-EB9-1 | claim-for-design | **not testable (no data yet)** | EB9/calib mech-layout - mech-layout on family.novel_sealed_zero_shot/final_mean >= -0.1 → no data<br>EB9/calib mech-layout - max:ridge,replay on family.novel_sealed_zero_shot >= 0.2 → no data | RES-E seed-mean rule (its manifests: dev means); 5 sealed seeds. |
| RES-E-MECH | H-EB9-2 | claim-for-design | **not testable (no data yet)** | EB9/calib mech-layout - mech-layout on family.few_shot_cumulative_sealed/family.few_shot_fresh_sealed > 0.0 → no data | RES-E seed-mean rule (its manifests: dev means); 5 sealed seeds. |
| RES-E-MECH | H-EB9-3 | claim-for-design | **not testable (no data yet)** | EB9/noctx mech-layout family.novel_zero_shot < 0.4 → no data<br>EB9/noctx mech-layout - max:ridge,replay on family.few_shot_cumulative_all > 0.0 → no data | RES-E seed-mean rule (its manifests: dev means); 5 sealed seeds. No refutation clause was registered; 'collapse' read as novel zero-shot < 0.4. |
| RES-E-MECH | H-EB9-4 | own-failure | **not testable (no data yet)** | EB9/calib mech-layout - mech-layout on family.novelslot_zero_shot/family.novel_sealed_zero_shot < -0.05 → no data | RES-E seed-mean rule (its manifests: dev means); 5 sealed seeds. Own-failure. |
| RES-E-MECH | H-EB10-1 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10. L5 half is a bound. Dev verdict row: results/RES-E/REPORT.md:67. |
| RES-E-MECH | H-EB10-2 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10. Dev verdict row: results/RES-E/REPORT.md:68. |
| RES-E-MECH | H-EB10-3 | claim-for-design | **not testable** |  | outside the screening set or needs an unbuilt arm; Requires E-B10. Dev verdict row: results/RES-E/REPORT.md:69. |
| RES-E-MECH | H-EB10-4 | conditional | **not testable** |  | outside the screening set or needs an unbuilt arm; Manifest labels it '(interactive, if run)'. Requires E-B10 interactive. Dev verdict row: results/RES-E/REPORT.md:70. |
| RES-E-MECH | RES-E-EVALX-1 | control-or-bound | **not testable** |  | outside the screening set or needs an unbuilt arm; Id invented (<DESIGN>-<section>-<k>): the RES-E-EVALX manifest hypothesis has no id. Evaluator cross-check on dev seed 0 (reported at result |

Verdict counts per design: VCEN: not testable 86; REX: not testable 52, refuted 1; CRISP: not testable 41; VMWM: not testable 73; RES-E-MECH: not testable 20

## 5. Accounting checks (evaluator-measured bytes vs self-report; CPU)

| family | arm config | max KiB (mean) | self-report under-reported (cells) | CPU train s | CPU total s |
|---|---|---|---|---|---|
| EB6 | calib-replay | 1022 | 0/1 | 1.0 | 16.8 |

## 6. E-B11 persistence, every arm (save -> SIGKILL -> fresh process -> load -> identical queries)

Every screening cell restarts its learner at the middle and final evaluation rows and continues training in the restarted process (E-B11 protocol steps 2-6; E-B11's default base E-B4 calib = R5-SCREEN-EB4). Persistent improvement = final sealed score after the restarts minus the score of the original (untrained) checkpoint, E-B4 calib. Retrieval learners (`knn`, `hashmap`) answer from stored raw samples and do not count as persistent-parametric learning (E-B11 step 4).

| arm | cells | restart checks bitwise | within tolerance | E-B4 persistent improvement |
|---|---|---|---|---|
| replay | 1 | 1/1 | 1/1 | – |

## 7. Provenance

- Manifests (registered before running, hash-chained in experiments/REGISTRY.jsonl): R5-SCREEN-EB1, R5-SCREEN-EB12, R5-SCREEN-EB3, R5-SCREEN-EB3-IMPLB, R5-SCREEN-EB4, R5-SCREEN-EB5, R5-SCREEN-EB6, R5-SCREEN-EB7, R5-SCREEN-EB7-IMPLB, R5-SCREEN-EB8, R5-SCREEN-EB9; tuning: R5-TUNE-EB{1,3,4,5,6,7,8,9}.
- Generator: reviews/R5/make_report.py; metrics: experiments/R5-PLAN/famx.py; prediction readings: reviews/R5/prediction_rules.py; per-seed data: reviews/R5/report_data/; figures: reviews/R5/figures/.
