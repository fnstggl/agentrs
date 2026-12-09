# Phase 3 registration-candidate rule at S = 6: end-to-end validation (WS-STAT round 5)

Status: **PRE-SPECIFICATION**, committed before any run. DEVELOPMENT data only.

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
