# Phase 3 registration-candidate rule at S = 6: end-to-end validation (WS-STAT round 5)

Status: **ROUND 5 DONE.** (a) D3 at S 6 VALIDATED on every type. (d) The final contrast rule HOLDS except the named unequal-shape limitation (F1 6.0-6.2% with the d3 floor). The table is section 9.4; the S 6 scope statement is section 10. Sections 1-8 are the pre-specification (bd6469ec8). DEVELOPMENT data only.

* **Subject.** The complete registration-candidate statistics of Phase 3 at the design fixed by D6-109: W 64, **S 6**,
  E 4, DISC_D3 v3 (sha 0c94adfd...934df), Family A v2, reference v2.
* **Why.** S = 6 lies outside the scope validated by C6-SCI-3 (round 2: S 5) and by rounds 3-4 of the contrast work
  (S 5).
* **Budget.** The estimate in section 8 goes to the lead first. The lead sets a HARD cap, and nothing runs before the
  lead's OK.

The parts:
* (a) D3 per-claim size at S 6;
* (b) m* at S 6, which feeds the d3 floor;
* (c) per-type fresh-seed confirmation at S 6;
* (d) the final contrast rule end to end at S 6, which is the table the registration cites;
* (e) `p3_contrast` updated to the final rule, with fixtures API v3 for WS-P3B's cross-test.

All data come from round 2's Family A v2 banks (`r2/a2bank`). There are no new rollouts. Every experiment uses
**fresh labels**.

## 1. (a) D3 per-claim size at S = 6 (C6-SCI-3 scope extension)

**Code path.** Round 2's harness, unchanged: `a2_eval.run_unit`, `rule.assemble` with dproto = DISC_D3 v3, and the
verdict-preserving short cut after the first 250 subsamples.
* Cells are round 2's design-A cells with S = 6, named `<round-2 name>-S6`. Labels follow round 2's scheme with the
  new names, so the draws are fresh.
* A probe at S 6 (timing only) shows the round-2 path works unchanged at S 6. The boundary x values equal round 2's;
  they do not depend on S.

**Cells, on each of the 5 types:**

| cell | model | n | bar (round 2) |
|---|---|---|---|
| A4_k0-S6 | M2, kappa 4, Ec 4, null | 500 | 1% (null) |
| A4_k1-S6 | M2, kappa 4, at the boundary (also the null pool of (c)) | 1,250 | 5% |
| A1_k1-S6 | M1 (WS-DX weak positive), kappa inf, boundary | 1,000 | 5% |
| L-A4_random-S6, L-A4_wait_only-S6, L-A4_contingency_shuffled_replay-S6 | LFC per control | 1,000 each | 5% (secondary 3.75% reported) |
| G-A4_random-S6, G-A4_wait_only-S6 | LFC, generalisation (test-novel) | 1,000 each | 5% |
| FH-A_k4_E4-S6, FH-A_kinf_E4-S6 | binding learner-like frozen control | 1,000 each | 5% |

Mixing and catalysis also get **V-A-S6**, the vanish test on passive worlds (M3P), n 2,000, bar 5%.

**Classification (round 2's, unchanged).**
* HOLDS iff Clopper-Pearson hi <= bar; VIOLATED iff lo > bar; otherwise UNRESOLVED.
* **Every** UNRESOLVED cell is extended once to n 8,000 on round 2's independent `ext/` stream and classified on the
  extension alone. This is the uniform rule of round 4's amendment 4b.
* **Overall:** design A at S 6 is VALIDATED iff every cell HOLDS against its bar.

## 2. (b) m* at S = 6

* **Cells:** A4_k{2,3,4,5,6}-S6 on every type. n 1,000 for k 2 and 4 (they are also the power pools of (c)); n 600 for
  k 3, 5 and 6. k 1 comes from (a).
* **m\*(t)** = 0.05 x the k at which the per-claim P(VERIFIED) reaches 80%, by linear interpolation between adjacent
  grid points. This is round 3's rule, `p3_report.d3_power_curve`, with the S-6 cells.
* If 80% is not reached by k 6, m* is reported as "> 0.30" and the floor uses 0.30.
* **These m\* values are the d3 floor's thresholds in (d).** They are fixed by this rule before (d)'s report is
  computed.

## 3. (c) Per-type fresh-seed confirmation at S = 6

**A4 structure** (round 2's R9 family recombination, `a2_eval.family_outcome`):
* null: 250 families per arm from A4_k1-S6. Each type has K = 4 independent claims and an independent confirmation
  subsample.
* power: 200 families per true type from A4_k2-S6 and A4_k4-S6, with the other types null.
* Reported:
  * per-arm FWER under per-type confirmation, and the base (unconfirmed) rate;
  * per-type confirmed-discovery power at 2x and 4x;
  * the 6-arm independence upper bound.

**FH structure** (round 3's `a2_fh` design at S 6):
* FH-A_k4_E4 at the boundary.
* 1,000 families x 5 types. The 4 claims share worlds and every control table, the frozen table included; the
  confirmation is a fresh draw of everything.
* Labels `crucible6/statval/p5/v1/fh-family/S6/<type>/<f>`.
* Reported under the full v3 rule and under the frozen-LFC reading.

**No bar is pre-declared.** These are reported for the registration's error statement. Clopper-Pearson intervals are
given throughout.

## 4. (d) The final contrast rule end to end at S = 6: the registration's table

### 4.1 The rule (D6-108 + D6-109)

* **Per-seed AUC** over the shared worlds.
* **Directional test:** the exact permutation test over C(12, 6) = 924 splits; the smallest two-sided p is 2/924.
* **CI:** the permutation-inverted interval, used as the agreement condition only (D6-109 item 4).
* **NO DIFFERENT:** the permutation TOST at +-0.05, at the AUC and at every claim checkpoint, as an
  intersection-union test.
* **Floor d3:** an arm learns detectably iff at some claim checkpoint the one-sided sign-flip p < 0.05 (minimum
  1/64) AND its mean gain >= m*(type, S 6) from (b).
* **Holm:**
  * F1 = A2-intake, CAM vs 3 competitors, Holm over 3;
  * **F2 = the 4 other types x 3 competitors, Holm over 12** (attainable at S 6: 2/924 < 0.05/12).
* **Reporting (D6-109 item 3):** every verdict carries each arm's per-seed spread (SD of the per-seed AUC). The table
  reports its distribution per cell.

### 4.2 Implementation and labels

* The round-4 simulator (`p4_sim`) generalised to F2 Holm-12 and to a post-hoc floor. Every row stores, per arm and
  claim checkpoint, the mean gain and the sign-flip pass. The d3 floor is then applied with m*(S 6) from (b), so (d)
  can run while (b) runs.
* Labels `crucible6/statval/p5/v1/S6/<cell>/<i>`. Data model as rounds 3-4.

### 4.3 Cells (S 6, kappa 4 unless stated)

| part | cell | structure | n |
|---|---|---|---|
| size (truth delta = 0) | F1 intake a3, a4, a5, a5x, a6, a9, a10 | as round 4 (a9: CAM kappa 2 vs 3 x kappa 8; a10 the reverse) | 4,000 each |
| | F2 f2-a3, f2-a4, f2-a9 | the same structure on all 4 other types; Holm over 12 | 4,000 each |
| equivalence | pairs L3-0.05, L3-0.10, L3-0.15, L3-0.20, L2-0.10, P1L3-0.05, P1L3-0.10, P1L3-0.20 (intake) | as round 4 | 4,000 each |
| | F1 a7, a7u, a8 (intake); F2 f2-a7 | margin at every checkpoint | 4,000 each |
| power | F1 intake C0.10, C0.20 vs 3 F0; P1+C0.10, P1+C0.20 vs 3 P1 | 2x / 4x, against a non-learner and when both learn | 2,000 each |
| | F2 the same four profiles on all 4 other types | Holm over 12 | 2,000 each |

### 4.4 Classification (round 4's, applied to the FINAL rule)

* **The classified reading is the final rule** (the d3 floor at m*(S 6)), because that is the rule the registration
  cites. The rule without a floor is also reported.
* Bars:
  * size: P(FASTER or SLOWER) per family <= 5%;
  * equivalence: P(NO DIFFERENT, including within the margin) for x0 and per family <= 5%, wherever the truth differs
    by at least the margin somewhere.
* Classes:
  * VIOLATED iff the CP lower bound > 5%;
  * HOLDS iff not VIOLATED and the CP upper bound <= 6.0%;
  * UNRESOLVED otherwise.
* **Every point estimate above 5.5% is flagged.**
* **Every UNRESOLVED cell is extended once** to n 12,000 on an independent stream (`.../ext/...`) and classified on the
  extension alone.
* Unequal shape (a9, a10, f2-a9) is a named limitation (D6-109 item 3). It is classified and reported exactly as it
  comes out.
* CI miscoverage and the number of verdicts where the agreement condition binds are reported, not classified
  (D6-109 item 4).

### 4.5 The single table

Per cell, under the final rule, for x0 and per family: P(FASTER), P(SLOWER), P(NO DIFFERENT), P(NOT ANSWERED),
P(INCONCLUSIVE), with the true delta, the class, and the per-seed spread summary.

## 5. (e) `p3_contrast` at the final rule; fixtures API v3

* **`p3_contrast.evaluate_family(y, m_star, *, alpha=0.05)` becomes the final rule (API `statval-p3-contrast/v3`).**
  * Input: y = {type: {arm: [S, W, 5]}}, any S >= 2.
  * The family is every (type, competitor) pair given: F1 is one call with intake; F2 is one call with the 4 other
    types, so Holm runs over 12.
  * Each record carries:
    * the verdict, d, p_dir and its Holm-adjusted value;
    * the CI bounds, p_nd and its Holm-adjusted value, and each quantity's p_TOST;
    * the d3 learn flags;
    * the per-seed AUC spread of both arms.
* The bootstrap API (v2) stays as `evaluate_family_bootstrap_v2`, with its fixtures renamed `_v2`, for round 3's
  reproducibility.
* **Fixtures v3** (`tests/data/statval_p3_contrast_fixtures.json.gz`): S 6 families covering every verdict, an F2
  (Holm-12) family, a case decided by the floor, and one S 5 family (S-generic).
* Tests pin the definitions.

## 6. Scope of a validation, if it holds

* The registration-candidate rule at W 64, S 6, E 4 on Family A v2 world distributions, under the learning-curve and
  seed-heterogeneity structures of rounds 2-4.
* Not covered:
  * real learners' curves;
  * the separate-process verification path (D6-106 ruling 7; its bit-equivalence test remains a registration
    prerequisite);
  * seed x world interaction.

## 7. Operations

* CPUs 34 and 35 only, one process each, taskset outside every wrapper and on every waiter from its first line.
* Explicit PIDs only, and launches gated on a verified PID.
* Frozen code is exported per run; chunks record the code commit; chunks are atomic and resumable.
* Evidence: `evidence/raw/STAT-P3-R5-20261209/`, compact as round 4 (target <= 3 MB).

## 8. Budget estimate (unit costs measured at S 6 or taken from round 4's S 6 runs)

| item | unit costs | CPU-h |
|---|---|---|
| (a) per type: A4_k1 1,250 + A1_k1 1,000 + A4_k0 500 + 3 L + 2 G + 2 FH x 1,000; plus V-A on 2 types x 2,000 | full rule 0.13 s for the first 250, short cut 0.03 s after; LFC, gen and FH 0.03 s; vanish 0.022 s | 0.53 |
| (b) A4 k2 and k4 x 1,000 + k3, k5, k6 x 600, per type | about 0.05-0.13 s (more VERIFIED at higher k means fewer short cuts) | 0.54 |
| (c) FH family, 1,000 x 5 types x 5 evaluations | 0.031 s | 0.22 |
| (d) F1 7 x 4,000 + 3 x 4,000 + 4 x 2,000; F2 3 x 4,000 + 4,000 + 4 x 2,000; pairs 8 x 4,000 | F1 0.014 s, F2 0.06 s, pair 0.007 s (round 4's S 6 runs) | 0.65 |
| **runs** | | **1.94** |
| margin (x 1.25) | | 0.49 |
| extensions (every UNRESOLVED: D3 at n 8,000, contrast at n 12,000; allowance) | | 0.60 |
| tests, (e) fixtures, development | | 0.30 |
| **total** | | **about 3.3 CPU-h** |

* About 1.5 h wall on 2 CPUs.
* Stop rule: if the measured projection crosses the cap, I stop and ask.

## 9. Results (runs 18:44-19:36Z, 2026-12-09; code 3a2bd4fb9 for (a)-(c), 1bd7f8d32 for (d); report `r5/report/p5_results.json`)

### 9.1 (a) D3 per-claim size at S 6: VALIDATED on every type

Round 2's harness, bars and classification. Rates are P(VERIFIED) for the full-rule cells and P(LFC pass) for the
L, G and FH cells, in %.

| cell (bar) | intake | thermal | ignition | mixing | catalysis |
|---|---|---|---|---|---|
| A4_k0 null (1%) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| A4_k1 boundary (5%), n 1,250 | 0.32 | 0.72 | 0.48 | 0.32 | 0.48 |
| A1_k1 boundary, M1 (5%) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| L-A4 random / wait_only / shuffled replay (5%) | 2.20 / 0.30 / 0.80 | 1.30 / 2.10 / 1.40 | 1.30 / 1.80 / 1.20 | 0.70 / 0.60 / 1.00 | 1.10 / 1.00 / 1.60 |
| G-A4 random / wait_only (5%) | 0.70 / 0.20 | 2.50 / 2.20 | 1.50 / 1.50 | 1.90 / 1.50 | 1.00 / 1.10 |
| FH-A kappa_f 4, E 4 (5%) | 3.40 | 2.90 | 3.30 | n 1,000: 4.80 [3.56, 6.31] UNRESOLVED; **extension n 8,000: 3.23 [2.85, 3.64] HOLDS** | 1.90 |
| FH-A kappa_f inf, E 4 (5%) | 1.80 | 2.30 | 2.00 | 2.00 | 1.50 |
| V-A vanish, passive worlds (5%) | - | - | - | 1.10 | 0.95 |

* Every cell HOLDS against its bar.
* The worst structure is still the binding learner-like frozen control (FH-A kappa_f 4), at 1.9-3.4%, close to S 5's
  2.80-3.50%.
* Against the secondary 3.75% bar it is UNRESOLVED on intake, thermal and ignition. Only the primary bar is
  classified.

### 9.2 (b) m* at S 6 (the d3 floor's thresholds)

| type | P(VERIFIED) at k 1 / 2 / 3 / 4 / 5 / 6 | m* at S 6 | (S 5, round 3) |
|---|---|---|---|
| intake | 0.3 / 10.6 / 37.5 / 66.8 / 87.0 / 96.5 | **0.233** | 0.243 |
| thermal | 0.7 / 23.0 / 74.8 / 95.8 / 99.8 / 100 | **0.162** | 0.183 |
| ignition | 0.5 / 25.3 / 73.0 / 96.9 / 99.8 / 100 | **0.165** | 0.184 |
| mixing | 0.3 / 9.8 / 37.2 / 68.9 / 91.5 / 97.8 | **0.225** | 0.247 |
| catalysis | 0.5 / 13.1 / 45.5 / 74.6 / 91.0 / 99.2 | **0.216** | 0.228 |

### 9.3 (c) Per-type fresh-seed confirmation at S 6

**A4 structure** (round 2's R9 recombination; 250 null families, 200 per power cell):
* Per-arm FWER: base, unconfirmed, 8.80% [5.60, 13.02]; **per-type confirmation 0/250, 0.00 [0.00, 1.46]**. The 6-arm
  bound is <= 8.4% (from the CP upper bound).
* Confirmed-discovery power per type (true type only; no false confirmed claim in any power family):

  | type | 2x the margin | 4x the margin |
  |---|---|---|
  | intake | 3.5 | 71.0 |
  | thermal | 14.0 | 96.5 |
  | ignition | 15.5 | 98.5 |
  | mixing | 7.0 | 66.5 |
  | catalysis | 6.0 | 76.0 |

**FH structure** (1,000 arms; 4 claims share worlds and every control, the frozen table included; a fresh
confirmation):

| claim definition | per claim | first VERIFIED per type | base per arm | **per-type confirmation, per arm** | 6 arms (upper bound) |
|---|---|---|---|---|---|
| full DISC_D3 v3 rule | 1.32-2.30 | 4.5-8.6 | 33.1 [30.2, 36.1] | **0.60 [0.22, 1.30]** (6/1000) | 3.55 [1.32, 7.56] |
| frozen-LFC reading | 2.62-3.52 | 8.7-12.7 | 45.5 | 1.70 [0.99, 2.71] | 9.78 |

S 6 roughly halves S 5's FH figure (full rule 1.20%).

### 9.4 (d) THE TABLE: the final contrast rule end to end at S 6 (the registration cites this)

**Rule.**
* Exact seed-level permutation test (924 splits); Holm within F1 (intake x 3) or F2 (4 types x 3 = 12).
* Permutation-inverted CI as the agreement condition only.
* Permutation TOST +-0.05 at the AUC and every checkpoint.
* d3 floor at m*(S 6) of 9.2.
* kappa 4 unless stated.

**Columns.**
* "x0" is the first contrast: intake in F1; thermal in F2, whose m* is 0.162.
* F / S / ND / NA / INC = FASTER / SLOWER / NO DIFFERENT / NOT ANSWERED / INCONCLUSIVE, in %. "Within the margin"
  verdicts are counted in F and S.
* "family dir" = P(any directional verdict in the family).
* "no floor" is the same rule without the floor, reported.

| cell | truth delta_AUC | n | x0: F / S / ND / NA / INC | family dir | family ND | no floor: family dir | class (final rule) |
|---|---|---|---|---|---|---|---|
| **size: equal shape** | | | | | | | |
| F1 a3 P2 vs 3 P2 | 0 | 4,000 | 0.8 / 0.6 / 0 / 46.4 / 52.3 | 3.82 [3.25, 4.47] | 0 | 4.30 | HOLDS |
| F1 a4 FH every arm | 0 | 4,000 | 0.8 / 0.7 / 0 / 43.3 / 55.2 | 3.62 | 0 | 3.72 | HOLDS |
| F1 a5 FH on CAM only | 0 | 4,000 | 0.9 / 0.7 / 0 / 44.0 / 54.4 | 4.15 | 0 | 4.50 | HOLDS |
| F1 a5x FH on competitors only | 0 | 4,000 | 0.8 / 0.9 / 0 / 44.0 / 54.3 | 4.23 | 0 | 4.62 | HOLDS |
| F1 a6 F0 (nobody learns) | 0 | 4,000 | 0 / 0 / 0 / 100 / 0 | 0.00 | 0 | 4.00 | HOLDS |
| F2 a3 (Holm 12) | 0 | 4,000 | 0.2 / 0 / 0 / 4.1 / 95.7 | 2.70 | 0 | 2.77 | HOLDS |
| F2 a4 (Holm 12) | 0 | 4,000 | 0.1 / 0.1 / 0 / 5.0 / 94.8 | 2.73 | 0 | 2.75 | HOLDS |
| **size: unequal shape (named limitation)** | | | | | | | |
| F1 a9 CAM kappa 2 vs 3 kappa 8 | 0 | 4,000 | 0.2 / 2.2 / 0 / 47.0 / 50.5 | **6.02 [5.31, 6.81]** | 0 | 7.90 | **VIOLATED** |
| F1 a10 CAM kappa 8 vs 3 kappa 2 | 0 | 4,000 | 2.5 / 0.1 / 0 / 46.0 / 51.4 | **6.20 [5.47, 6.99]** | 0 | 10.67 | **VIOLATED** |
| F2 a9 (Holm 12) | 0 | 4,000 | 0.1 / 0.5 / 0 / 4.1 / 95.3 | 4.95 [4.30, 5.67] | 0 | 5.58 | HOLDS |
| **equivalence (truth >= the margin somewhere)** | | | | | | | |
| L3 0.05 / 0.10 / 0.15 / 0.20 (pairs) | 0.008 / 0.016 / 0.024 / 0.032 | 4,000 | ND 0 in each; NA 99.9 / 98.0 / 89.1 / 69.0; F 0.1 / 1.7 / 10.2 / 30.1 | | **0** | (no floor: false ND 29.2 / 4.9 / 0.5 / 0.03) | HOLDS (all) |
| L2 0.10 (pair) | 0.050 | 4,000 | 2.2 / 0 / 0 / 97.8 / 0 | | **0** | (no floor: false ND 3.8) | HOLDS |
| P1+L3 0.05 / 0.10 / 0.20 (pairs) | 0.008 / 0.016 / 0.032 | 4,000 | ND 0; F 2.1 / 6.3 / 21.1; NA 87.7 / 67.4 / 21.3 | | **0** | | HOLDS (all) |
| F1 a7 / a7u / a8 (margin at every checkpoint) | 0.05 | 4,000 | ND 0; F 3.1 / 1.3 / 99.9 | | **0** | | HOLDS (all) |
| F2 a7 (Holm 12) | 0.05 | 4,000 | ND 0; F 1.4 | | **0** | | HOLDS |
| **power (reported)** | | | | | | | |
| F1 C 0.10 vs 3 F0 (2x vs a non-learner) | 0.10 | 2,000 | **2.4** / 0 / 0 / 97.4 / 0.2 | 2.45 | 0 | 68.45 | |
| F1 C 0.20 vs 3 F0 (4x) | 0.20 | 2,000 | **34.3** / 0 / 0 / 65.5 / 0.2 | 34.30 | 0 | 97.05 | |
| F1 P1+C 0.10 vs 3 P1 (2x, both learn) | 0.10 | 2,000 | **13.0** / 0 / 0 / 68.7 / 18.4 | 18.40 | 0 | 34.45 | |
| F1 P1+C 0.20 vs 3 P1 (4x, both learn) | 0.20 | 2,000 | **57.8** / 0 / 0 / 21.0 / 21.2 | 66.50 | 0 | 78.30 | |
| F2 C 0.10 / C 0.20 vs 3 F0 | 0.10 / 0.20 | 2,000 | F 7.0 / 83.5 (x0 = thermal) | 16.85 / 99.05 | 0 | 99.85 / 100 | |
| F2 P1+C 0.10 / 0.20 vs 3 P1 | 0.10 / 0.20 | 2,000 | F 19.8 / 87.8 | 54.35 / 99.10 | 0 | 57.55 / 99.10 | |

**Also measured.**
* **CI agreement condition:** it never bound a verdict (0 cases in every cell).
* **CI miscoverage, reported** (the CI is not a 95% interval for delta, D6-109 item 4):
  * 4.4-5.9% where the arms differ only in location;
  * 6.4-16.8% under non-shift alternatives (unequal shape, late learning, learner vs non-learner).
* **Per-seed AUC spread** (D6-109 item 3), median SD for CAM / competitor at x0:
  * equal-shape cells: 0.08-0.17, ratio about 1;
  * a9 0.159 / 0.096 and a10 0.098 / 0.160, ratio about 1.6.
  * The full distribution (median, p10, p90 per cell) is in `p5_results.json`.
* **Flags** (point estimate > 5.5%): F1 a9 (6.02) and a10 (6.20) only.
* No (d) cell needed an extension.

### 9.5 (e) `p3_contrast` at the final rule

* `p3_contrast.evaluate_family` is the final rule (API v3, commit 801785793).
* Fixtures v3 (8 families, every verdict, F2 Holm-12, floor-decided, S 5 and S 6) were sent to WS-P3B for the
  cross-test.
* The bootstrap v2 API and its fixtures are kept under `_bootstrap_v2` / `_v2` names.
* Tests: `test_statval_p3.py` 31, `test_statval_p5.py` 4.

## 10. Verdict and the S = 6 scope statement

**(a) C6-SCI-3 at S 6: VALIDATED on all five types** (round 2's bars; one extension, mixing FH-A kappa_f 4: HOLDS).

**(d) The final contrast rule at S 6.**
* VALIDATED wherever the arms' seed distributions differ only in location: every equal-shape size cell, FH on either
  or both sides, F1 and F2.
* Equivalence holds in every cell: false NO DIFFERENT 0%.
* The d3 floor is required for that. Without it the TOST gives 29% at L3-0.05.
* **Named limitation, as D6-109 requires:** under unequal seed-distribution shape (kappa 2 vs kappa 8 at equal
  means), the F1 directional error is **6.0-6.2% with the d3 floor at S 6** (VIOLATED; 7.9-10.7% without the floor).
  * That is above the "about 5%" measured at S 5 with the floor. The floor at S 6 is lower (m* fell 0.01-0.02), so it
    filters slightly less.
  * F2 under Holm over 12 holds (4.95%).
* **Power the registration should state (F1, intake).**
  * Against a non-learner: 2.4% at 2x and 34.3% at 4x. Below m* (0.233) a difference is not answerable, by design.
  * When both arms learn: 13.0% at 2x and 57.8% at 4x.

**Scope statement for C6-SCI-3 at S = 6** (citable):

> At the Phase 3 design (W 64, S 6, E 4), DISC_D3 v3 (sha256 0c94adfd...7f934df; levels protocol e50c1d5f...), Family
> A v2 (round 2 banks, block 60000-63999; 512 worlds per split, 256 for thermal and ignition), reference v2, on the
> in-process verification path, the D3 per-claim size holds against round 2's bars on every type:
> * full rule at the boundary 0.32-0.72% (null 0%);
> * least-favourable per-control readings: repro 0.3-2.2%, generalisation 0.2-2.5%;
> * binding learner-like frozen control (FH-A, kappa_f 4, E 4) 1.9-3.4%, mixing 3.23% at n 8,000;
> * the vanish test on passive worlds 0.95-1.10%.
>
> Per-type fresh-seed confirmation gives a per-arm family-wise error of 0/250 [0, 1.46%] (A4 structure) and 0.60%
> [0.22, 1.30] (FH structure, full rule). Across 6 arms the independence upper bound is 3.55% (FH).
>
> m* at S 6: intake 0.233, thermal 0.162, ignition 0.165, mixing 0.225, catalysis 0.216.
>
> Not covered: the separate-process verification path until its bit-equivalence test passes (D6-106); real learners;
> seed x world interaction.

## 11. CPU, deviations and operations

**CPU, measured from chunk metadata:**

| item | CPU-h |
|---|---|
| (a) + (b) | 1.00 |
| FH family | 0.19 |
| (d) | 0.50 |
| tests, (e) and development | about 0.3 |
| **total** | **about 2.0** |

That is against the 3.3 estimate and the 4.0 hard cap, which was never approached.

* **Deviations:** none from the pre-specification.
  * The evidence encoding was compacted before commit: the floor inputs are stored as each arm's largest passing gain,
    and the spreads live in the results file. Reproduction of every verdict is checked at export.
* **Operations:** every waiter was pinned from its first line; every chained launch was gated on a verified PID;
  explicit PIDs only.

## 12. Reproduction

* Code:
  * (a)-(c): 3a2bd4fb9 (frozen `code-3a2bd4fb9`);
  * (d): 1bd7f8d32;
  * report and evidence: c6/stat-1 HEAD.
* Banks: `r2/a2bank`.
* Commands:

```
python -m crucible6.statval.p5_d3 run --out R5 --bank-dir R2/a2bank --v3-sha 0c94adfd...934df --part a|b [--ext]
python -m crucible6.statval.p5_d3 fh --out R5/fhfam --bank-dir R2/a2bank --v3-sha 0c94adfd...934df
python -m crucible6.statval.p5_sim run --out R5 --bank-dir R2/a2bank --cells <name ...>
python -c "from crucible6.statval.p5_report import report; report(R5, evidence=...)"
```

* Evidence: `evidence/raw/STAT-P3-R5-20261209/` (2.08 MB, SHA256SUMS).
