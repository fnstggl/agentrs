## 5. Pre-registered predictions (frozen before any feasibility check; sha256 of §5 recorded in PROGRESS.md)

### 5.0 Protocol for judging these predictions

- **Learners.**
  - VCEN rungs V0, V0+, V1, V2, V3, each in a **declared** arm (schema from `public_info["x_layout"]`) where the
    family declares one, and a **schema-free** arm.
  - V4, V5 and V6 run only where a "not worth it" (NW) prediction names them.
- **Baselines** (paired, same seeds and events; tuning on seed 100 with ≤ 4 configurations each, as for VCEN):
  - **B-RF**: RF ridge, the calibration "ridge" (= V0);
  - **B-RP**: MLP 128-128 + reservoir replay (1,000), the calibration "replay";
  - **B-DER**: DER++ (`clr.neural` key `derpp`), same buffer;
  - **B-R1**: the best Round-1 proposal for the family, named per family. It is reported as "not run" if the Round-5
    team cannot port it to `clr.evalx`; it is never substituted;
  - **B-RP-L**: the fairness arm. B-RP given the same declared schema: per-slot input blocks feed per-slot
    sub-networks; a declared `e`/`ctx` block enters multiplicatively (hidden ⊙ linear(e));
  - **B-KNN**: kNN over the raw stream at equal bytes, a reference from R2-CAP;
  - **ORACLE**: VCEN with evaluator-supplied regime; diagnostic only.
- **Evaluation.**
  - Run through `clr.evalx`. The confirmatory test uses **5 sealed seeds**; dev seeds {0, 1, 2} are for development
    only.
  - Metric names follow `clr.bench.calibrate` (final_mean = mean dev_anchor/sealed score over valid trained
    capabilities after the last event; family diagnostics as defined there) or the evaluator's §11 metrics.
  - Calibration numbers quoted below are dev-seed context only, never the comparison itself.
- **Decision rule** (95% t-intervals over sealed seeds; paired for comparisons):
  - absolute claim "m ≥ θ": supported if the interval's lower bound is ≥ θ − 0.02 and the mean is ≥ θ; refuted if
    the upper bound is < θ;
  - comparative claim "m_A ≥ m_B + δ": supported if mean(A − B) ≥ δ and the lower bound is > 0; refuted if the upper
    bound of (A − B) is < δ;
  - band claim "|m_A − m_B| ≤ δ": supported if the interval lies inside [−δ, δ]; refuted if it lies entirely outside;
  - everything else is **inconclusive**, and is reported as such.

### 5.1 E-B1 — exact compatible learning (B-R1: ICL, best of hard/relaxed variants in `src/clr/icl`)

| id | arm / rung | prediction | refutation | §29 |
|---|---|---|---|---|
| P1.1 | V0+ (schema-free: affine + RF, evidence λ), calib | low_energy_final_mean ≥ 0.90 (B-RF −0.324, B-RP −1.000 in calibration); low_energy_unit_probe_mean ≥ 0.90 | upper bound < 0.90 | L2, L3 |
| P1.2 | V0+, calib | ordinary_final_mean ≥ 0.99; span_final ≥ 0.95 (B-RF 0.742); forgetting_max ≤ 0.02 | any upper bound below its threshold (forgetting: lower bound > 0.02) | L3 |
| P1.3 | V1, V2, calib + full | exactly 1 version per slot in every seed; all metrics within ±0.01 of V0+ | any seed with ≥ 2 versions **and** span_final below V0+ by > 0.01 | — (must not hurt) |
| P1.4 | V0+, hard_noise | low_energy_final_mean ≥ B-RF − 0.02; ordinary_final_mean ≥ 0.98 | paired upper bound < −0.02 | L3 |
| P1.5 | V0+ vs ICL | calib: ≥ ICL − 0.02 on span_final; hard_noise: ≥ ICL + 0.10 on ordinary_final_mean (hard constraints conflict under noise) | interval of the difference entirely below the margin | — |

### 5.2 E-B2 — independent information capacity (B-R1: H1 dense exact HDAM at equal bytes)

| id | arm / rung | prediction | refutation | §29 |
|---|---|---|---|---|
| P2.1 | V0+ vs B-RF at equal D | \|Δ final_mean\| ≤ 0.03 (no structural capacity gain) | interval outside ±0.03 | — |
| P2.2 | V1, V2 | ≤ 2 versions per seed (saturation inflates the noise estimate instead of triggering spawns); \|V1 − V0+\| ≤ 0.03 | ≥ 3 versions in any seed, or V1 < V0+ by > 0.03 | — |
| P2.3 | all VCEN vs B-KNN at equal bytes | B-KNN ≥ best VCEN + 0.20 (VCEN is not a fact store) | difference interval entirely below 0.20 | — |
| P2.4 | V0+ vs H1 dense (equal bytes) | \|Δ\| ≤ 0.03 (same capacity law: rank ≤ D per output) | interval outside ±0.03 | — |

### 5.3 E-B3 — generalisation under protected updates (B-R1: H3 with "both" projection, plus X1 AEN if ported)

| id | arm / rung | prediction | refutation | §29 |
|---|---|---|---|---|
| P3.1 | V0+ declared (tensor φ_rf′(x) ⊗ [e, 1]) | fresh final_mean ≥ 0.93 (B-RF 0.867); boundary ≥ 0.85 (B-RF 0.741); unseen_region ≥ 0.55 (B-RF 0.457); novel_zero_shot ≥ 0.75 (B-RF 0.510, B-RP 0.398) | any upper bound below its threshold | L3, L4 |
| P3.2 | V0+ declared | forgetting_max ≤ 0.08 (B-RF 0.164); forgetting_mean ≤ 0.02; protected − fresh gap ≤ 0.04 (B-RF 0.067) | lower bound above the threshold | L3 (not the §29 0.02 worst-task target) |
| P3.3 | V0+ schema-free | \|novel_zero_shot − B-RF\| ≤ 0.05 (without the tensor family, nothing to compose with) | interval outside ±0.05 | — |
| P3.4 | V3 schema-free | the segment-constant-column tensor family is admitted in ≥ 4/5 seeds within the first 50% of events; novel_zero_shot ≥ 0.65 | < 3/5 seeds admit it, or upper bound < 0.65 | L4 (learned structure) |
| P3.5 | V1, V2 declared | ≤ 2 versions per seed; within ±0.02 of V0+ on fresh, boundary and novel | ≥ 3 versions in any seed with a loss > 0.02 | — |
| P3.6 | V0+ declared vs H3-both | ≥ +0.15 on fresh, boundary and novel_zero_shot | any difference interval entirely below +0.15 | — |
| P3.7 | V4 vs V3 (both declared) | protected split ≥ 0.99 for V4 (anchors tol-exact), but fresh, boundary and unseen_region ≤ V3 + 0.02 (NW2) | V4 − V3 lower bound > +0.02 on any of the three | L1 (finite set) only |

### 5.4 E-B4 — hidden recurring mechanisms (B-R1: X3 VFML, online, no evaluator window)

| id | arm / rung | prediction | refutation | §29 |
|---|---|---|---|---|
| P4.1 | V1 declared (per-slot block features, cue NIW) | final_mean ≥ 0.75 (Bayes ceiling 0.899; B-RF 0.577; B-RP 0.616); novel_comp_mean ≥ 0.55 (B-RF 0.069; B-RP 0.067); forgetting_max ≤ 0.10, forgetting_mean ≤ 0.02 | any upper bound below its threshold (forgetting: lower bound above) | L3, L4 |
| P4.2 | V1 declared | 0.20 ≤ novelslot_mean ≤ novel_comp_mean − 0.15 (B −0.26 / −0.21): per-slot libraries **do not** transfer a mechanism to a slot where it was never trained; the untrained slot falls back to the prior predictive | novelslot ≥ novel_comp − 0.05 (cross-slot transfer would contradict the design's own account) or upper bound < 0.20 | stated limit |
| P4.3 | V1 declared | total versions ∈ [P_used − 2, P_used + 4], where P_used = number of distinct trained (slot, mechanism) pairs (`private["slot_mech_pairs"]`); **not** K; per-slot ARI(version, true mechanism) ≥ 0.8 | outside the band in ≥ 3/5 seeds, or ARI upper bound < 0.8 | L5 (growth tracks pairs, not tasks: 40 tasks → ≈ P_used) |
| P4.4 | V1 − V0+ (declared) | ≥ +0.15 on final_mean (versioning, not the substrate, carries E-B4) | difference upper bound < 0.15 | — |
| P4.5 | V2 − V1 (declared) | ≤ +0.03 (NW1) | lower bound > +0.03 | — |
| P4.6 | V1 schema-free (per-channel versions, RF over all inputs) | final_mean ≥ 0.65; novel_comp_mean ≥ 0.40 | upper bound below either | L4 |
| P4.7 | no_cue control | every VCEN arm ≤ Bayes (−0.002) + interval half-width, and ≥ B-RF | a mean above Bayes + half-width = leak flag | control |
| P4.8 | **fairness**: B-RP-L vs V1 declared | B-RP-L closes ≥ 50% of the novel_comp gap between B-RP and V1. **VCEN's own added-value claim**: V1 ≥ B-RP-L + 0.05 on final_mean | the VCEN claim is refuted if the difference upper bound is < 0.05 | — |
| P4.9 | V1 declared vs X3-online | ≥ X3 − 0.03 on final_mean and novel_comp | difference upper bound < −0.03 | — |

### 5.5 E-B5 — contextual conflict (B-R1: H3 kns-ridge-m2 router and X3 VFML online; no schema declared)

| id | level / rung | prediction | refutation | §29 |
|---|---|---|---|---|
| P5.1 | observable, V1 | final_mean ≥ 0.98 | upper bound < 0.98 | L3 |
| P5.2 | noisy, V1 (independent mode) | ≥ 0.92 (Bayes 0.957; B-RF 0.872; B-RP 0.861) | upper bound < 0.92 | L3 |
| P5.3 | missing, V1 (independent mode) | ≥ 0.53 (Bayes 0.573; B-RF 0.500; B-RP 0.480) | upper bound < 0.53 | L3 |
| P5.4 | history, V1/V2 schema-free | ≤ B-RP + 0.05 (**no gain without a declared history layout**); with a declared layout (if BENCH adds it, Q-SYNVCEN-1): ≥ 0.80 | schema-free lower bound > B-RP + 0.05 (would show that VCEN learns history routing schema-free, i.e. that my account is wrong) | — |
| P5.5 | indistinguishable, V1/V2 | Bayes − 0.05 ≤ final_mean ≤ Bayes + half-width (Bayes 0.229); leak pair: e_k + e_k′ interval contains 1 | mean above Bayes + half-width (leak) or below Bayes − 0.05 | control |
| P5.6 | noisy + missing, V1 vs H3 router | ≥ H3 router + 0.10 | difference upper bound < 0.10 | — |
| P5.7 | mode swap (stream mode on missing) | independent − stream ≥ 0.02 | difference upper bound < 0.02 (mode is then irrelevant) | diagnostic |

### 5.6 E-B6 — revision and recurrence (B-R1: X3 VFML online; no cue unless stated)

| id | preset / rung | prediction | refutation | §29 |
|---|---|---|---|---|
| P6.1 | calib, V1 stream mode | final_mean (current regime) ≥ 0.90 (B-RF 0.234; B-RP 0.730); savings ≥ 0.60 (B-RF 0.308; B-RP 0.033); final_on_same_regime_old_phases ≥ 0.90 (B-RP 0.723) | any upper bound below its threshold | L3 under F |
| P6.2 | calib, V1 | 3 ± 1 versions per slot in ≥ 4/5 seeds; median re-identification after a recurrence ≤ 3 events | < 3/5 seeds in band, or median > 5 events | L5 |
| P6.3 | calib, V1 | final_on_other_regimes ≤ 0.10. This is correct behaviour (revised cells, family F): with no cue, a single query cannot be both. A learner > 0.5 on current **and** other regimes would be a leak flag | lower bound > 0.10 | F |
| P6.4 | sparse, V1 | unchanged channels keep 1 version and score ≥ 0.95 at every evaluation point; final_mean ≥ 0.92 (B-RP 0.898) | unchanged-channel score upper bound < 0.95 at any point | L3 |
| P6.5 | long, V1 | savings ≥ 0.70; 3 ± 1 versions per slot | upper bound < 0.70 | L3, L5 |
| P6.6 | calib, V2 − V1 | final_mean difference ≤ 0.02 (NW1); V2 median re-identification ≤ V1's | lower bound > 0.02 | — |
| P6.7 | calib, V1 vs X3-online / B-DER | ≥ X3 − 0.05; ≥ B-DER + 0.10 on final_mean | difference upper bound below the margin | — |

### 5.7 E-B7 — feature expansion (B-R1: X1 AEN log-mode admission; initial map declared affine)

| id | mode / rung | prediction | refutation | §29 |
|---|---|---|---|---|
| P7.1 | zero, V1 (no expansion) | phase1_final_mean ≥ 0.85 **and** phase2_final_mean ≤ 0.70: shell data spawn input-region versions routable by the x-distribution cue model. **Versioning substitutes for representation by partitioning input space** | phase1 upper bound < 0.85, or phase2 lower bound > 0.70 | — |
| P7.2 | zero, V3 | phase1_final_mean ≥ 0.90; phase2_final_mean ≥ 0.80; shell_final ≥ 0.80 (B-RF −0.442 / 0.805 / 0.807; B-RP −0.852 / 0.715 / 0.715) | any upper bound below its threshold | L2, L3, L4 |
| P7.3 | overlap, V3 mode B (FullArchive backfill) | phase1_final_mean ≥ 0.80; phase2_final_mean ≥ 0.75 | either upper bound below | L2, L3 |
| P7.4 | overlap, V3 mode C (10% reservoir backfill, labelled approximate) | phase1_final_mean ≥ 0.70 | upper bound < 0.70 | L3 (approx) |
| P7.5 | zero, V4-on-V1 (protected residual, no admission) vs V3 | phase2 ≤ V3 − 0.05 (NW2) | difference lower bound > −0.05 | — |
| P7.6 | zero, V3 vs X1 AEN | ≥ X1 − 0.03 on phase1 and phase2 | difference upper bound < −0.03 | — |

### 5.8 E-B8 — long-horizon plasticity (B-R1: H1 tensor-product HDAM)

| id | preset / arm | prediction | refutation | §29 |
|---|---|---|---|---|
| P8.1 | h1000, V0+ declared tensor (D_rf′ = 128), unmatched memory (16.9 MB, reported) | final_mean ≥ 0.90 (B-RF 0.792; B-RP 0.870); acq_late ≥ acq_early − 0.03; acq_new_mech ≥ 0.60 (B-RF 0.482; B-RP 0.624); acq_novel ≥ 0.90 (B-RP 0.823); acq_minus_fresh ≥ +0.30 (positive transfer against a fresh VCEN on the same events) | any upper bound below its threshold (late-vs-early: difference upper bound < −0.03) | L3, D, L4 |
| P8.2 | h10000, same | final_mean ≥ B-RP − 0.04 (B-RP 0.920); acq_new_mech ≥ 0.50; acq_late ≥ acq_early − 0.05 | upper bound below the margin | D |
| P8.3 | V1/V2 declared, h1000 | ≤ 1 extra version per slot per 1,000 shifts; within ±0.01 of V0+ | > 2 extra versions with a loss > 0.01 | — |
| P8.4 | matched memory (E-B12 long preset, budgets ≤ 1 MB) | B-RP ≥ every VCEN rung (dense statistics are byte-inefficient: at 357 KB, D ≤ 298 in total) | VCEN − B-RP lower bound > 0 at any budget ≤ 1 MB | L5 (negative) |
| P8.5 | h1000 schema-free V3 | tensor family discovered (segment-constant e) in ≥ 4/5 seeds before shift 300; final_mean ≥ 0.85 | < 3/5 seeds, or upper bound < 0.85 | L4 |
| P8.6 | h1000, V6 − V5 (and V5 − V3) | \|Δ final_mean\| ≤ 0.01 and \|Δ acq_late\| ≤ 0.01 (NW3, NW4) | interval outside ±0.01 | — |
| P8.7 | h1000, V0+ declared vs H1-TPR | \|Δ\| ≤ 0.03 (same idea: structured features) | interval outside ±0.03 | — |

### 5.9 E-B9 — novel causal compositions (B-R1: X3 VFML / IMPL-W factored library, online, no window)

| id | preset / rung | prediction | refutation | §29 |
|---|---|---|---|---|
| P9.1 | calib (noisy codes), V1 declared (per-variable versions, ctx block as cue) | novel_zero_shot ≥ 0.55 (B-RF 0.263; B-RP 0.315); novel_dev_zero_shot ≥ 0.55; acquisition ≥ 0.85 (B-RF 0.810) | any upper bound below its threshold | L4 |
| P9.2 | calib, V1 | few_shot_cumulative ≥ 0.75 (B-RF 0.419; B-RP 0.634) **and** ≥ few_shot_fresh(B-RF) − 0.10: no negative transfer (fresh ridge 0.841) | either comparison refuted | L4 (G) |
| P9.3 | calib, V1 | 0.25 ≤ novelslot_zero_shot ≤ novel_zero_shot − 0.10 (no cross-variable transfer; stated limit) | novelslot ≥ novel − 0.03, or upper bound < 0.25 | stated limit |
| P9.4 | no_context, V1 | novel_zero_shot ≤ 0.40; few_shot_cumulative ≥ 0.65 | zero-shot lower bound > 0.40 (leak suspicion), or few-shot upper bound < 0.65 | L4 |
| P9.5 | calib, V1 vs X3-online | ≥ X3 − 0.05 on novel_zero_shot | difference upper bound < −0.05 | — |
| P9.6 | calib, V2 − V1 | ≤ +0.03 (NW1) | lower bound > +0.03 | — |

### 5.10 E-B10 — continual RL (B-R1: X3 VFML + CEM online; OA online world model; budgets matched)

| id | interface / level | prediction (V1 declared unless stated) | refutation | §29 |
|---|---|---|---|---|
| P10.1 | offline proxy | L1 ≥ 0.90 (B 0.859 / 0.893); L2 ≥ 0.55 (0.382 / 0.313; history-likelihood routing from one transition); L3 ≥ 0.90 (0.858 / 0.868); L4 ≥ 0.65 (0.582 / 0.598); L5 ≥ 0.60 (0.559 / 0.504) | any upper bound below its threshold | L3/L4, each level separately |
| P10.2 | offline L5, V2 − V1 | ≥ +0.03 (learned transitions for sparse recurring shifts: **the one family where V2 is predicted to pay**) | difference upper bound < 0.03 | — |
| P10.3 | interactive (matched interaction and CEM budgets) | normalised final mean: L1 ≥ 0.75 (ridgewm 0.704), L3 ≥ 0.72 (0.664), L5 ≥ 0.15 (0.050); unseen objectives: L1 ≥ 0.80 (0.786), L3 ≥ 0.78 (0.768) | upper bound below its threshold | L4 (zero-shot planning) |
| P10.4 | interactive L3, vs OA | ≥ OA + 0.10 | difference upper bound < 0.10 | — |

### 5.11 E-B11 — persistence (base E-B4; also revision preset)

| id | rung | prediction | refutation | §29 |
|---|---|---|---|---|
| P11.1 | V0+–V3, float mode | kill/restart outputs bitwise equal in 100% of cells (same thread count); persistent improvement (final − R_orig) > 0 with interval | any non-bitwise cell | L7 |
| P11.2 | V0+–V3, canonical mode | bitwise across thread counts 1 vs 2. Float mode is **not**: ≥ 1 differing output in ≥ 1 cell when threads differ (if float mode is also bitwise there, the canonical mode's cost is not justified at bench scale) | canonical mode non-bitwise in any cell | L7 |
| P11.3 | all | outputs identical with retrieval disabled (`uses_retrieval_at_inference = False`; the archive is never read at inference) | any difference | L7 |
| P11.4 | all | a 1-ulp perturbation of any sealed snapshot, registry family or closure config item is detected (refused / downgraded) in 100% of trials; probe-only detection would catch fewer (REPRO-1: 5–8 / 20) | any undetected perturbation | L1 |

### 5.12 E-B12 — fixed-memory Pareto frontier (strict accounting)

| id | preset / arm | prediction | refutation | §29 |
|---|---|---|---|---|
| P12.1 | E-B4 base, V1 declared | infeasible at 16 KB (no configuration with ≥ 1 version per trained pair fits; reported as excluded). At 262 KB, 1 MB and 4 MB: VCEN ≥ B-RP + 0.10 (B-RP 0.532 / 0.633 / 0.660). At 64 KB: VCEN ≥ B-RP − 0.05 | at any of the three larger budgets, difference upper bound < 0.10 | L5 |
| P12.2 | E-B4 base, schema-free | B-RP ≥ VCEN at every budget (**VCEN's most uncomfortable prediction**) | VCEN − B-RP lower bound > 0 at any budget | L5 (negative) |
| P12.3 | E-B4 base, V1 declared vs B-RP-L | at 262 KB and 1 MB: VCEN ≥ B-RP-L (paired) | upper bound of VCEN − B-RP-L < 0 at both | — |
| P12.4 | capacity preset (E-B2 base) | B-KNN ≥ max(B-RP, VCEN) + 0.15 at every budget ≥ 64 KB; \|B-RP − VCEN\| ≤ 0.05 | — (either refuted by its interval) | — |
| P12.5 | long preset (E-B8 base) | B-RP ≥ VCEN at ≤ 1 MB (= P8.4); at 4 MB VCEN ≥ B-RP − 0.03 | as stated | L5 |

### 5.13 "Not worth its complexity" predictions (the adversarial core)

| id | claim | where tested | what would rescue the rung |
|---|---|---|---|
| NW1 | V2 − V1 ≤ +0.03 everywhere except E-B10 L5 (P10.2) and E-B5 history with a declared layout | P4.5, P6.6, P9.6, P5.4 | ≥ +0.03 with interval on ≥ 2 families besides E-B10 L5 |
| NW2 | V4 (protected residual) is not better than V3 by > 0.02 on fresh / boundary / unseen splits, and V4-on-V1 is worse than V3 on new expressivity | P3.7, P7.5 | V4 − V3 lower bound > +0.02 on E-B3 fresh or E-B7 phase2 |
| NW2b | a replay-trained, unprotected residual committed transactionally (copy-on-write) matches V4 within 0.02 at matched bytes | E-B3, E-B7 (arm "V3+RR") | V4 beats V3+RR by > 0.02 |
| NW3 | V5 reduces persistent bytes by < 10% and changes scores by ≤ 0.01 on every bench family; its value is only as a repair for over-allocation and for never-recurring-regime streams, **which the bench does not contain** (Q-SYNVCEN-2) | all V5 runs | ≥ 25% byte reduction with ≤ 0.01 loss on any family |
| NW4 | V6 − V5 within ±0.01 (analytic core: plasticity loss is capacity/rank, not dormancy) | P8.6 | V6 − V5 lower bound > +0.01 on E-B8 acq_late |
| NW5 | V0+ − V0 is the largest single-rung gain on E-B1, E-B3, E-B8 (the substrate, not versioning) | P1.1, P3.1, P8.1 | another rung's gain larger on ≥ 2 of the 3 |
| NW6 | V1 − V0+ is the largest single-rung gain on E-B4, E-B5, E-B6, E-B9 | P4.4 etc. | V0+ − V0 or V2 − V1 larger on ≥ 2 of the 4 |
| NW7 | V3 − V2 matters only on E-B7 (declared) and on schema-free E-B3 / E-B8 (structure discovery) | P7.2, P3.4, P8.5 | V3 − V2 ≥ +0.03 on any other family |

### 5.14 What would falsify VCEN as a whole

- **F1 (no advantage on structured streams).** Consider VCEN's five favoured tests: P4.1 novel_comp, P6.1 final,
  P7.2 phase1 and phase2, P9.1 novel_zero_shot, and P10.1 L5. If the best VCEN rung is refuted on ≥ 3 of the 5, VCEN
  is not a better learner than replay on the streams it was designed for.
- **F2 (the gain is the prior, not the operator).** VCEN may win those tests while B-RP-L, given the same schema,
  matches it within 0.03 on ≥ 3 of the 5 (P4.8 and analogues). Then exact versioned evidence adds nothing beyond the
  declared factorisation, and a simpler design (trained encoder + replay + exact readout) should be preferred.
- **F3 (the six-step operator is unsafe).** V1 loses > 0.02 to V0+ on any compatible family (E-B1, E-B2, E-B3,
  E-B8), i.e. false-spawn control fails.
- **F4 (implementation leak).** Any VCEN arm above Bayes + half-width on E-B4 no_cue or E-B5 indistinguishable, or
  an RI leak-pair sum interval excluding 1.
- **F5 (integrity claim false).** Any undetected tamper of a sealed closure (P11.4), or a G1.3 snapshot changing
  output bits while its manifest verifies.

### 5.15 §29 levels targeted per rung

| rung | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---|---|---|---|---|---|---|
| V0 | — | yes (cumulative ridge, tol) | E-B1 ordinary only | — | constant state | — | yes (same threads) |
| V0+ | — | yes (+ canonical bitwise) | E-B1 incl. low-energy; E-B3/E-B8 partly | E-B3, E-B8 (declared) | constant state | — | yes (canonical: any threads) |
| V1 | sealed snapshots (G1.3, region = whole space) | per version | under F on E-B6; recurring E-B4 | E-B4, E-B9 novel compositions | versions track pairs/regimes | via Stage C | yes |
| V2 | protected-routing region (G2.2) | per version | marginal | marginal | — | — | yes |
| V3 | gated-residual region (G3.3) | exact backfill (Case 1 bitwise, Case 2 tol) | E-B7 | E-B7 expressivity; schema-free structure | **fails** with exact backfill (archive ∝ N); mode C only | — | yes |
| V4 | finite set only (G4.1) | — | not expected | — | — | — | yes |
| V5 | — | — | — | — | bytes (mode C), recoverability (mode B) | — | yes |
| V6 | — | — | not expected | — | — | — | — |

**Honest summary of the L3 outlook.** The §29 L3 thresholds are mean degradation ≤ 0.005 and worst ≤ 0.02
(normalised). VCEN is predicted to meet them only on E-B1, and possibly E-B8 with the declared tensor family. On E-B3,
E-B4 and E-B9 the predicted worst-task forgetting (≤ 0.08–0.10) misses 0.02. VCEN reduces forgetting relative to
both baselines there, but does not reach the milestone.

