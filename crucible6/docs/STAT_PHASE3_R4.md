# Phase 3 contrast redesign: validation of the seed-level rule (WS-STAT round 4)

Status: **ROUND 4 DONE: NOT VALIDATED as a whole** (holds under location differences; fails under unequal seed-distribution shape; floor d3 selected; section 10). Sections 1-8 are the pre-specification (b94fab119); 4a/4b are the amendments, recorded before their runs; 9-12 are the results. DEVELOPMENT data only.

* Subject: the seed-level redesign of the Phase 3 primary contrast adopted in **D6-108**, after round 3
  (`docs/STAT_PHASE3_CONTRASTS.md`) found the drafted hierarchical bootstrap's directional size at 11.5-18.1% under
  seed heterogeneity.
* Scope: the lead's round-4 brief, items (a)-(e).
* **Budget.** The estimate in section 8 goes to the lead before any run. The lead sets a HARD cap from it, and nothing
  runs before the lead's OK.

## 1. The rule under test (D6-108), exactly

**Per-seed values.** For arm a and seed s (S seeds per arm), with the worlds of the sealed block as fixed design
points:

```
v[a, s]    = mean over the W worlds of A[a, s, w]          A = fsum_k lambda_k gain[a, s, w, k] (exact trapezoid lambda)
g[a, s, k] = mean over the W worlds of gain[a, s, w, k]    gain = level at checkpoint k - level at the initial weights
```

**Permutation reference.** For a contrast CAM vs X: pool the 2S seed values (CAM first).
* PI is every split of the pool into two groups of S: |PI| = C(2S, S) = 252, 924 and 12,870 at S = 5, 6 and 8.
* D_pi = mean(group 1) - mean(group 2). The observed difference d = mean(CAM) - mean(X) is the identity split.
* Every count uses the lead's tie tolerance, 1e-12.

**Directional test** (D6-108 item 1).
* p_dir = #{pi: |D_pi| >= |d| - 1e-12} / |PI|, two-sided and exact.
* The smallest attainable p is 2/252 = 0.0079 at S = 5.
* At alpha 0.05 the per-test level is 12/252 = 4.76% at S = 5, 46/924 = 4.98% at S = 6 and 642/12,870 = 4.99% at
  S = 8 (no ties).

**CI condition (item (b); PRE-DECLARED: the permutation-inverted interval).**
* CI95 = {delta: p(delta) >= 0.05}, where p(delta) is the two-sided permutation p of the shifted data, CAM - delta
  against X.
* For a split with m CAM seeds in group 1, D_pi(delta) = D_pi - delta (2m - S) / S. The interval is found by
  bisection outward from d on each side (60 halvings).
* **Why this interval and not Welch:**
  1. It agrees with the test by construction. 0 lies outside it exactly when the unadjusted permutation test
     rejects, and the draft requires the test and the interval to agree in direction.
  2. It makes the same exchangeability assumption as the test and no normality assumption. Round 3 showed skewed
     seed distributions under late learning.
  3. A Welch interval would disagree with the test in the skewed cells and silently cost power.
* **What it assumes:** a location shift between the arms' seed distributions. Its coverage under non-shift
  alternatives (unequal variance, skew) is exactly what (b) measures.

**Equivalence test (item (c); PRE-DECLARED: the seed-level permutation TOST of shifted data, Delta = 0.05).** For each
quantity q in {AUC v, g_1, g_2, g_3, g_4}:

```
p_up(q) = #{pi: D_pi(+Delta) <= d_q - Delta + 1e-12} / |PI|        (H0: delta_q >= +Delta)
p_lo(q) = #{pi: D_pi(-Delta) >= d_q + Delta - 1e-12} / |PI|        (H0: delta_q <= -Delta)
p_TOST(q) = max(p_up, p_lo);  p_ND = max over the 5 quantities      (intersection-union, as drafted)
```

* Reason: the same reference distribution as the directional test, exact at the margin under the shift model, and
  no normality assumption.
* **Reported comparator, not selectable in this round:** Welch's TOST on the same seed values (two one-sided t-tests
  with Welch-Satterthwaite df). It is reported only to inform a further redesign if the permutation TOST fails.

**Floor (item (d)).** "Arm a learns detectably" iff at some claim checkpoint k the one-sided exact sign-flip test of
g[a, ., k] against 0 gives p < 0.05:

```
p_flip = #{eps in {+1, -1}^S: sum_s eps_s |g_s| >= sum_s g_s - 1e-12} / 2^S
```

* The minimum p is 1/32 at S = 5. At S = 5 the test rejects iff all 5 seed gains are strictly positive.
* Two definitions are compared:
  * **(i) "d3"**: the sign-flip condition AND mean_s g[a, s, k] >= m*(type), with m* the measured D3 MDE of round 3
    (intake 0.243, thermal 0.183, ignition 0.184, mixing 0.247, catalysis 0.228). This is the drafted definition,
    with its detectability part moved to seed level.
  * **(ii) "seed"**: the sign-flip condition alone, with no magnitude threshold.
* A contrast is AT FLOOR iff neither arm learns detectably. Every result is also reported with no floor ("none").

**Verdict per contrast** (as drafted, the seed rule dropped).
* NOT ANSWERED at floor.
* FASTER iff Holm-adjusted p_dir < 0.05, d > 0 and CI95 lo > 0. SLOWER is the mirror.
* NO DIFFERENT iff Holm-adjusted p_ND < 0.05 and neither directional verdict.
* "within the margin" when both pass.
* INCONCLUSIVE otherwise.
* Holm (evalx.l1a2.holm, imported) runs within the family, separately over p_dir and over p_ND.

**Families** (D6-108 item 2):
* F1 = A2-intake, CAM vs 3 competitors, Holm over 3. Confirmatory.
* F2 = per other type, CAM vs 3 competitors, Holm over 3. Descriptive; its family-wise rate is per type only.
* Item (e) also evaluates F2 under Holm over all 12, for the lead's seed-count decision.

**Code:** `src/crucible6/statval/p4_rule.py` (rule), `p4_sim.py` (cells, runs), `p4_report.py`; tests in
`tests/test_statval_p4.py`.
* The tests pin every definition on hand-made inputs: split counts, exact minimum p-values, the TOST at the margin,
  sign-flip counts.
* The CI bisection is checked against an exhaustive breakpoint scan at S = 5.

## 2. The generative model

The model is round 3's, unchanged (STAT_PHASE3_CONTRASTS section 2):
* round 2's Family A v2 banks, reference-v2 competent outcomes and random-pool outcomes;
* per-seed competence from comonotone Beta quantiles (kappa);
* learner-like initial weights, FH: x_f 0.05, kappa_f 4;
* profiles F0, P1, P2, L3:d, L2:d, C:d, which are additive;
* worlds shared by every arm and checkpoint (W 64); E 4 episodes x 2 agents per (seed, checkpoint) evaluation, drawn
  independently.

Differences from round 3:
* the number of seeds S is a cell parameter (5, 6 or 8);
* lambda is the exact trapezoid (D6-108 correction);
* **every experiment uses FRESH labels** `crucible6/statval/p4/v1/S<S>/<type>/<cell>/<i>`. Round 3's diagnostic
  experiments are not reused, so this validation is independent of the post-hoc evidence that motivated the redesign.

No new rollouts.

## 3. Cells

Notation: "CAM X vs 3 Y" is an F1-shaped family (one CAM arm, three independent competitor arms of profile Y), on the
named type. "pair" is CAM vs one competitor, which has the least Holm protection. kappa is 4 unless stated. S is 5
unless stated.

### (a) Directional size and robustness: truth delta = 0 at every checkpoint (bar 5% per family)

| cell | structure | types | n |
|---|---|---|---|
| a1 | P1 vs 3 P1, kappa inf | intake | 4,000 |
| a2 | P1 vs 3 P1 | intake | 4,000 |
| a3 | P2 vs 3 P2 | all 5 | 4,000 |
| a4 | P2 vs 3 P2, FH initial weights on every arm | all 5 | 4,000 |
| a5 | P2 vs 3 P2, FH on CAM only | intake | 4,000 |
| a5x | P2 vs 3 P2, FH on the competitors only | intake | 4,000 |
| a6 | F0 vs 3 F0 (nobody learns) | all 5 | 4,000 |
| a9 | CAM P2 kappa 2 vs 3 P2 kappa 8 (unequal seed variance, equal means) | all 5 | 4,000 |
| a10 | CAM P2 kappa 8 vs 3 P2 kappa 2 | intake | 4,000 |

That is 25 cells.
* Quantities: P(FASTER or SLOWER) per family (classified) and for x0, under the floor readings none, d3 and seed.
* Classification is on "none" (the conservative bound for every floor, as accepted in round 3).
* Also reported: P(NO DIFFERENT), the correct verdict here.

### (b) CI coverage (bar: miscoverage <= 5%)

* In every cell of (a), (c) and the power cells: P(true delta_AUC of x0 lies outside the CI95).
* Classified in every cell of (a) and (c). In the power cells it is reported.

### (c) Seed-level equivalence (bar: P(NO DIFFERENT) <= 5% whenever the truth differs by >= the margin somewhere)

| cell | structure | n |
|---|---|---|
| L3-0.05, L3-0.10, L3-0.15, L3-0.20 | pair: CAM L3:d vs F0 | 4,000 each |
| L2-0.10 | pair: CAM L2:0.10 vs F0 | 4,000 |
| P1L3-0.05, P1L3-0.10, P1L3-0.20 | pair: CAM P1+L3:d vs P1 | 4,000 each |
| a7 | CAM P2+C:0.05 vs 3 P2 (margin at every checkpoint) | all 5 types; 4,000 |
| a8 | as a7, kappa inf | intake; 4,000 |
| a7u | CAM P2+C:0.05 kappa 2 vs 3 P2 kappa 8 | intake; 4,000 |

The 8 L/P1L cells are the **late-learning cells**.
* Classified under each floor reading separately (none, d3, seed). The quantity is P(NO DIFFERENT, including "within
  the margin") for x0 and per family.
* Reported: Welch TOST (comparator), P(NOT ANSWERED), P(INCONCLUSIVE).

### (d) Floor selection (the lead's criterion, pre-declared; the definition is chosen by it alone)

1. A floor definition **passes** iff, in every late-learning cell of (c), its false NO DIFFERENT rate (x0, with that
   floor) has a point estimate <= 5.0% and is not VIOLATED (Clopper-Pearson lo <= 5%).
2. Among the passing definitions, the one with the **higher P(FASTER) against a non-learner at 2x the margin** is
   selected. The deciding cell is `d-C0.10`: intake, CAM C:0.10 vs 3 F0, kappa 4, S 5, n 2,000; the measure is
   FASTER on x0.
   * Tie-break if the point estimates are equal: the higher P(FASTER) at 4x (`d-C0.20`, n 2,000).
   * Then (ii), the simpler definition.
3. If neither passes, no definition is selected. Both are reported and the lead decides.

### Power cells (reported, no bar; S 5, n 1,000 unless stated)

* Intake: CAM C:0.10 and C:0.20 vs 3 F0, at kappa inf and 4. The kappa-4 ones are d-C0.10 and d-C0.20, n 2,000.
* Intake: CAM P1+C:0.10 and P1+C:0.20 vs 3 P1, at kappa inf and 4.
* Other 4 types: CAM C:0.10 and C:0.20 vs 3 F0, kappa 4.
* Reported per floor reading: P(FASTER) for x0, P(NOT ANSWERED), P(INCONCLUSIVE), CI coverage, and the mean CI
  half-width.

### (e) Seed-count sensitivity (for the lead's decision; reported, size cells also classified)

* **Size, F1 (intake)** at S 6 and 8: a3, a4, a9, n 6,000 each. At S 5 these are (a)'s cells.
* **Power, F1 (intake, kappa 4)** at S 5, 6 and 8:
  * both learn: CAM P1+C:0.10 / P1+C:0.20 vs 3 P1;
  * against a non-learner: CAM C:0.10 / C:0.20 vs 3 F0;
  * n 1,000 (the S 5 rows are the power cells above).
* **F2 under Holm over 12 vs Holm per type** at S 5, 6 and 8. One experiment is the four other types, each with CAM
  vs 3 competitors (16 arms, 12 contrasts), n 1,000:
  * `f2-null`: P2 vs 3 P2 on every type;
  * `f2-C0.10` and `f2-C0.20`: CAM C:d vs 3 F0 on every type.
* Reported per S:
  * the 12-contrast family-wise error (null);
  * the per-contrast P(FASTER) under Holm-12 and under per-type Holm-3, from the same p-values;
  * Holm-12's attainability: smallest p 2/C(2S, S) against 0.05/12 = 0.0042.

Every family above includes the floor readings, the CI and the TOST, so every cell also feeds (b) and the reported
equivalence rates.

## 4. Classification (pre-declared)

**The rule.**
* VIOLATED iff the Clopper-Pearson 95% lower bound > 5%.
* HOLDS iff not VIOLATED and the CP upper bound <= 6.0%.
* UNRESOLVED otherwise.

**Why the 1-point tolerance.**
* The seed-level tests are exact. Their nominal levels are 4.76-4.99% per test, and Holm keeps a family at or below
  5%.
* An exactly nominal rate can never show an upper bound <= 5% at any n. The tolerance only absorbs Monte Carlo
  error: at n 4,000 an exact-level rate of 4.76% lands HOLDS with about 95% probability.
* HOLDS therefore certifies "<= 6% with 95% confidence, and not shown above 5%". It does not certify "<= 5%".

**Extension (the only one).**
* An UNRESOLVED classified cell is extended once to n 12,000 on an independent stream (labels `.../ext/...`) and
  classified on the extension alone.
* At most 4 extensions. If more are needed, they are reported UNRESOLVED and the lead is asked first.

**Overall.** The D6-108 rule is VALIDATED in this scope iff every classified cell of (a), (b) and (c) HOLDS under
the selected floor (and under "none" for (a)). Otherwise the report names the failing cells and their structure.

### 4a. Amendment (the lead's approval of b94fab119, before any run)

* "HOLDS iff CP hi <= 6.0%" is accepted as the Monte Carlo tolerance.
* **In addition, every classified cell whose POINT estimate exceeds 5.5% is flagged and listed separately in the
  report, whatever its class.** This covers the directional size of (a) and (e), the miscoverage of (b), and the false
  NO DIFFERENT of (c), under every floor reading reported.
* The hard cap is **3.5 CPU-h**. If the projection crosses it, I stop and ask.

### 4b. Amendments during the run (the lead's approval; recorded BEFORE any extension and before the diagnostic)

1. **Extensions.** EVERY classified cell that is UNRESOLVED after its pre-declared n is extended to n 12,000 on an
   independent stream (labels `crucible6/statval/p4/v1/ext/...`) and classified on the extension alone.
   * This replaces the 4-extension limit of section 4.
   * The rule applies uniformly to every UNRESOLVED cell, with no selection by result.
   * The list of UNRESOLVED cells is computed by the report code from the completed pre-declared cells, and every one
     is extended.
2. **POST-HOC DIAGNOSTIC: outside the pre-specification. It validates nothing.**
   * **Why.** The D6-108 test was VIOLATED at the unequal-variance stress: intake a9 7.42% and a10 10.38% per family.
   * **Tests compared** (module `statval/p4_diag.py`):
     * the studentized permutation test: the Welch t statistic permuted over the same C(2S, S) splits, exact under
       exchangeability and the standard Behrens-Fisher fix;
     * Welch's t;
     * the D6-108 test.
   * **Data.** Experiments are regenerated exactly from the round-4 labels; the regenerated estimate must equal the
     stored d bit for bit. Each is joined to the stored statistics (the floors and the CI).
   * **Cells.** a9 on all 5 types, intake a10, a3 and a4 (first n 2,000 each), and the 4 intake kappa-4 power cells
     (d-C0.10, d-C0.20 at n 2,000; pw-P1C0.10-k4, pw-P1C0.20-k4 at n 1,000).
   * **Reported**, under no floor and the d3 floor:
     * directional rate per family and for x0, with FASTER and SLOWER separately;
     * Holm within the family; direction from the estimate.
   * The pre-specified classes (including a9/a10 VIOLATED) are reported exactly as they come out, beside the d3-floor
     readings.
3. The hard cap stays **3.5 CPU-h**.

## 5. Scope of a validation, if it holds

* The D6-108 rule at W 64, E 4, S 5, on Family A v2 world distributions, for the learning-curve structures of section
  2.
* Not covered: real learners' curve shapes; correlation between a seed's initial weights and its learning; seed x
  world interaction; CAM-specific outcome distributions.

## 6. Reproducibility, isolation and operations

* Runs on CPUs 34 and 35 (one process each). CPUs 90 and 91 stay idle except for pinned waiters.
* taskset is outside every wrapper, and **on every waiter from its first line**. Processes are stopped by explicit
  PIDs only, never `pgrep -f` / `pkill -f` (the round-3 slips, D6-108).
* Frozen code is exported per run. Chunks are written atomically, are resumable, and record the code commit.
* Evidence goes to `evidence/raw/STAT-P3-R4-20261209/` (target <= 2.5 MB, integer-coded like round 3's).

## 7. What a result does NOT establish

* A HOLDS is development evidence about the rule under the model, not about Phase 3's real learners.
* The (d) selection is the lead's criterion applied mechanically. It is not a judgement of which floor is "right".

## 8. Budget estimate (measured unit costs; the lead sets the HARD cap)

**Unit costs.** Measured on one idle core, excluding warm-up; each experiment covers every floor reading, the
TOSTs and one CI:

| family shape | S 5 | S 6 | S 8 |
|---|---|---|---|
| F1 family (4 arms, 3 contrasts) | 0.010 s | 0.012 s | 0.023 s |
| pair | 0.005 s | 0.006 s | 0.012 s |
| F2 four-type family (16 arms, 12 contrasts) | 0.055 s | 0.052 s | 0.090 s |

Computing the CI for every contrast instead of one adds about 50%, included below.

| item | experiments | CPU-h |
|---|---|---|
| (a) 25 F1 cells x 4,000 | 100,000 x 0.015 s | 0.42 |
| (c) 8 pairs x 4,000 + 7 F1 x 4,000 | 32,000 x 0.008 + 28,000 x 0.015 | 0.19 |
| power cells (16 cells; 2 at n 2,000) | 18,000 x 0.015 | 0.08 |
| (e) size S 6 / 8: 3 + 3 cells x 6,000 | 18,000 x 0.018 + 18,000 x 0.035 | 0.27 |
| (e) power S 6 / 8: 4 + 4 cells x 1,000 | 4,000 x 0.018 + 4,000 x 0.035 | 0.06 |
| (e) F2: 3 cells x 3 S x 1,000 | 9,000 x about 0.1 | 0.25 |
| **runs** | | **1.27** |
| contention and estimate margin (x 1.25) | | 0.32 |
| extensions (at most 4 x 12,000 at up to 0.035 s) | | 0.47 |
| tests and development | | 0.40 |
| **total** | | **about 2.5 CPU-h** |

* Wall time is about 1 h on 2 CPUs.
* **Stop rule:** I track the measured CPU after each part. If the projection crosses the cap the lead sets, I stop
  and ask before continuing.

## 9. Results (code 6b6044cca; runs 17:46-18:29Z, 2026-12-09; report `r4/report/p4_results.json`)

Rates are in %, with Clopper-Pearson 95% intervals. Classification follows section 4 and amendments 4a/4b. Every
UNRESOLVED cell was extended (6 cells, n 12,000; section 9.6).

### 9.1 (a) Directional size: HOLDS except under unequal seed-distribution shape (S 5, per family, no floor)

| cell | intake | thermal | ignition | mixing | catalysis | class |
|---|---|---|---|---|---|---|
| a3 P2 | 4.42 | 4.30 | 4.52 | 4.67 | 4.60 | HOLDS (all) |
| a4 P2, FH every arm | 3.50 | 4.23 | 4.10 | 3.50 | 4.10 | HOLDS (all) |
| a6 F0 | 4.12 | 0.70 | 0.05 | 3.70 | 3.67 | HOLDS (all) |
| **a9 CAM kappa 2 vs kappa 8** | **7.42 [6.63, 8.28]** | 4.67 | 4.78 | **7.88 [7.06, 8.75]** | **7.03 [6.25, 7.86]** | **VIOLATED (intake, mixing, catalysis)**; HOLDS (thermal, ignition) |

Intake-only cells:

| cell | rate | class |
|---|---|---|
| a1 P1, kappa inf | 4.55 | HOLDS |
| a2 P1 | 5.00 [4.35, 5.72] | HOLDS |
| a5 FH on CAM only | 4.23 | HOLDS |
| a5x FH on the competitors only | 4.90 | HOLDS |
| **a10 CAM kappa 8 vs kappa 2** | **10.38 [9.45, 11.36]** | **VIOLATED** |

* **The failure is directional.** a9's false verdicts are SLOWER (intake x0: 168 SLOWER vs 7 FASTER). a10's are FASTER
  (153 vs 6).
* **Mechanism.** At kappa 2 a seed distribution is strongly right-skewed (Beta(0.41, 1.59) at P2 on intake). Its
  5-seed sample usually sits below its mean, so complete seed separation from a low-variance arm occurs although the
  means are equal. The exact permutation test is exact for EQUAL DISTRIBUTIONS, not equal means.
* **With the selected d3 floor:** a9 4.6-5.7% and a10 5.1%. Catalysis a9 (5.7) is flagged.
* **Per contrast (x0):** 0-4.8% everywhere.

### 9.2 (b) The permutation-inverted CI: agreement exact, coverage fails under non-shift alternatives

* **The CI condition never bound a verdict: 0 cases in every cell.** CI95 lo > 0 exactly when the unadjusted test
  rejects, as designed.
* **Miscoverage of the true delta_AUC (x0).**
  * HOLDS in every equal-shape (a) cell (0.45-5.22%) and every margin cell a7 / a8 (4.7-5.3%, three after
    extension).
  * VIOLATED:
    * unequal shape: a9 5.85-8.45, a10 8.75, a7u 8.85;
    * late learning: L3 8.6-11.5, L2 17.8, P1L3-0.10 5.65 [5.24, 6.08] on extension;
    * learner against non-learner (power cells, reported): 14-21.
* **Reading.** The interval assumes a location shift. Wherever the arms' seed distributions differ in shape (one
  learns, the other is flat; or the variances differ), it is not a 95% interval for delta. As the CI condition it is
  harmless, because it is implied by the test. As a reported interval it must not be described as covering delta.

### 9.3 (c) Seed-level equivalence: the TOST alone fails under skewed late learning; the d3 floor holds

False NO DIFFERENT for x0 (pairs, Holm over 1), at n 4,000 unless stated:

| cell | no floor (class) | d3 floor | seed floor | Welch TOST comparator, no floor | NOT ANSWERED with d3 (of 4,000) |
|---|---|---|---|---|---|
| L3-0.05 | **30.58 [29.15, 32.03] VIOLATED** | 0.00 HOLDS | **6.35 [5.61, 7.15] VIOLATED** | 29.0 | 3,995 |
| L3-0.10 | **5.75 [5.05, 6.52] VIOLATED** | 0.00 HOLDS | 2.08 HOLDS | 5.3 | 3,920 |
| L3-0.15 / L3-0.20 | 1.10 / 0.10 HOLDS | 0.00 | 0.55 / 0.05 | 0.9 / 0.1 | 3,650 / 2,991 |
| L2-0.10 | n 4,000 5.67 UNRESOLVED; **extension (n 12,000) 5.37 [4.97, 5.78] HOLDS** | 0.00 | 2.27 | 5.2 | 3,919 |
| P1L3-0.05 / 0.10 / 0.20 | 0.38 / 0.05 / 0.00 HOLDS | 0.00 | 0.33 / 0.05 / 0.00 | 0.3 / 0.1 / 0.0 | 3,557 / 2,947 / 1,126 |
| a7 (5 types), a8, a7u: margin at every checkpoint (F1) | 0.00 HOLDS (all) | 0.00 | 0.00 | 0.0 | 148-3,976 |

* The seed-level TOST inherits the few-seed failure under skew, exactly as the bootstrap TOST did in round 3.
* Welch's TOST is no better.
* At a constant margin difference (a7/a8/a7u) the intersection-union test is very conservative (0%).

### 9.4 (d) Floor selection (the lead's criterion, applied mechanically): **d3 is selected**

* **"seed" FAILS** the false-NO-DIFFERENT criterion at L3-0.05: 6.35% [5.61, 7.15], point above 5.0 and VIOLATED.
* **"d3" passes in every late-learning cell** (0.00%). It is the only passing definition, so the power comparison does
  not arise.
  * For the record, P(FASTER) on d-C0.10 (2x vs a non-learner): d3 2.15% [1.56, 2.89], seed 45.7%.
  * At 4x (d-C0.20): d3 29.05%, seed 88.0%.
* **What d3 costs.** A contrast is NOT ANSWERED whenever neither arm's mean gain reaches m* (0.18-0.25) at a
  checkpoint where all its seeds gain.
  * FASTER against a non-learner falls to 1.7-4.3% at 2x and 27.7-65.3% at 4x.
  * At kappa inf, a perfectly resolved advantage of 0.10 or 0.20 over a non-learner is NOT ANSWERED in 100%.
  * When both arms learn (P1 + C, intake): 8.9% at 2x and 46.2% at 4x.

### 9.5 (e) Seed-count sensitivity (F1 intake, kappa 4; no floor / d3 floor)

| S | smallest p (two-sided) | size a3 / a4 | size a9 (unequal shape) | FASTER vs non-learner 2x / 4x | both learn 2x / 4x |
|---|---|---|---|---|---|
| 5 | 0.0079 | 4.4 / 3.5 | **7.4** / 5.0 | 46.1 / 88.1; d3 2.1 / 29.0 | 16.2 / 52.8; d3 8.9 / 46.2 |
| 6 | 0.0022 | 4.3 / 4.0 | **7.3** / 5.1 | 64.9 / 98.2; d3 1.9 / 28.6 | 21.7 / 65.4; d3 12.5 / 56.9 |
| 8 | 0.00016 | 4.5 / 4.9 | **7.2** / 5.1 | 85.6 / 99.8; d3 0.9 / 26.8 | 35.1 / 84.2; d3 15.7 / 71.4 |

The S 6 and S 8 size cells are classified at n 6,000. a3 and a4 HOLD; a9-S6 and a9-S8 are VIOLATED (7.33 and 7.22).

**F2 (4 types x 3 contrasts; no floor).** Under Holm over 12 vs per-type Holm over 3:
* Null, any of the 12 contrasts directional:
  * Holm-12: 0.0 / 1.3 / 4.0 at S 5 / 6 / 8. It cannot reject at S 5 (2/252 > 0.05/12).
  * per-type Holm-3: 15.1 / 14.9 / 16.2. That is about 4 types x 4%, family-wise per type only, as D6-108 states.
* Power per contrast against a non-learner, 2x:
  * Holm-12: 0 / 87.0 / 98.6;
  * Holm-3: 83.0 / 92.5 / 98.8;
  * with the d3 floor, every one of these is 0.8-2.9%.
* At 4x: Holm-12 0 / 99.6 / 100; with d3 about 50%.

**Reading.** More seeds buy power, substantially when both arms learn (at 4x with d3: 46 / 57 / 71%), and make
Holm-12 attainable at S >= 6. **More seeds do not fix the unequal-shape size problem** (7.2-7.4% at every S).

### 9.6 Extensions (amendment 4b: every UNRESOLVED cell, n 12,000, independent streams)

| cell, quantity | n 4,000 | extension | class |
|---|---|---|---|
| intake / ignition / catalysis a7 and mixing a3: miscoverage | 5.1-5.45 UNRESOLVED | | HOLDS (all 4) |
| P1L3-0.10: miscoverage | UNRESOLVED | 5.65 [5.24, 6.08] | VIOLATED |
| L2-0.10: false ND without the floor | 5.67 UNRESOLVED | 5.37 [4.97, 5.78] | HOLDS |

### 9.7 POST-HOC DIAGNOSTIC (amendment 4b.2; outside the pre-specification; validates nothing)

n 2,000 per cell; directional rates per family (power: FASTER x0); no floor / d3 floor.

| cell | D6-108 permutation | studentized permutation | Welch t |
|---|---|---|---|
| intake a9 | 7.20 / 4.70 | **7.20 / 4.70 (identical)** | 4.20 / 2.35 |
| thermal / ignition / mixing / catalysis a9 | 4.80 / 4.90 / 8.30 / 6.85 | identical | 4.30 / 4.50 / 5.30 / 5.00 |
| intake a10 | 10.50 / 4.70 | identical | 5.05 / 2.30 |
| intake a3 / a4 | 4.20 / 3.10 | identical | 1.95 / 1.70 |
| power d-C0.10 (2x vs non-learner) | 46.1 / 2.15 | identical | **3.4** / 0.1 |
| power d-C0.20 | 88.1 / 29.05 | identical | 14.85 / 6.8 |
| power P1C0.10 / P1C0.20 (both learn) | 16.2 / 52.8 | identical | 1.8 / 16.5 |

* **The studentized permutation test makes exactly the same decisions as the D6-108 test in every cell.**
  * At S 5 under Holm over 3, only p = 2/252 or 4/252 can reject a family's first hypothesis.
  * Both statistics put the completely separated splits at the extreme, so they reject the same experiments.
  * It is no fix at this S.
* **Welch's t** keeps size at or near 5% in the unequal-shape cells (4.2-5.3) and is conservative elsewhere (1.7-2.0).
  It loses nearly all power: 3.4% against 46.1% at 2x vs a non-learner.

## 10. Verdict and recommendation

### 10.1 Verdict on the pre-specified cells

**The D6-108 rule is NOT VALIDATED as a whole.** It holds in the structures that differ only in location.

| item | holds | fails |
|---|---|---|
| (a) directional size | every equal-shape cell, FH on either or both sides, every type (3.5-5.0%) | unequal seed-distribution shape: a9 (intake, mixing, catalysis 7.0-7.9%; thermal and ignition hold), a10 10.4%; and at S 6 and 8 (7.2-7.3%) |
| (b) CI coverage | location-shift-like cells | every non-shift cell; the CI condition itself never binds |
| (c) equivalence | the TOST with the d3 floor everywhere (0%); without a floor at the margin cells | without a floor (L3-0.05 30.6%, L3-0.10 5.75%), and with the seed floor (6.35%) |
| (d) | the criterion selects d3 | |

27 point estimates above 5.5% are listed in `p4_results.json` (`flags_point_above_5.5`), all in the failing
structures above.

### 10.2 Recommendation for the lead

1. **Floor: d3, as the criterion selects.**
   * It is the only definition that prevents false NO DIFFERENT under skewed late learning.
   * Its price: contrasts against a non-learner are answerable only once some arm's mean gain reaches m* (0.18-0.25).
     A difference of 0.10 against a non-learner is NOT ANSWERED, however precise.
   * The registration should say so in its "what a result does not establish" text.
2. **Directional test: keep the D6-108 exact permutation test; do not replace it with the studentized test.** The
   studentized test made identical decisions in every cell, so round 5 for it would change nothing.
   * Under unequal seed-distribution shapes the directional error is 7-10% per family without the floor, and 4.6-5.7%
     with d3, against the bar of 5. The registration must name this limitation. The test is exact for "the arms'
     seed outcomes are exchangeable", not for "equal mean learning speed" when shapes differ.
   * Welch's t would restore size, but at 3-15% power where the permutation test has 46-88%. I do not recommend it.
   * Possible mitigation for registration: report the per-arm seed dispersion with every verdict, and qualify a
     directional verdict whose two arms differ strongly in seed spread.
   * If you want a guarantee under unequal shapes, the remaining candidates are a pre-registered dispersion check
     (for example a verdict reported only where the seed SD ratio is below a bound) or a different estimand. Either
     would need a round 5. I would not spend it unless real learners show such spread.
3. **CI:** keep the permutation-inverted interval as the agreement condition (it never binds). Do not report it as a
   95% interval for delta: it under-covers wherever the arms differ in shape (6-21%).
4. **Seeds: S 6 is the cheapest step that matters.**
   * F1 power with d3 at 4x when both learn: 46 → 57%. Against a non-learner without the floor at 2x: 46 → 65%.
   * Holm over 12 becomes attainable in F2.
   * S 8 adds more: 71% and 86%.
   * Neither changes the unequal-shape problem or the d3 floor's cost against non-learners.
   * CAM training scales with S: S 6 is +20% and S 8 +60% of CAM's 255 CPU-h.
   * My order of value: S 6 if compute allows; S 8 only if the both-learn comparison is the one that matters.
5. **Keep F2 per-type Holm-3, as ruled.** Its across-type family-wise rate is about 15% under the null; the reports
   must say it is per type.

## 11. Deviations, incidents and CPU

**CPU, measured from chunk metadata:**

| item | CPU-h |
|---|---|
| runs (incl. the 6 extensions) | 1.26 |
| post-hoc diagnostic | 0.06 |
| tests, timing and development | about 0.15 |
| **total** | **about 1.5** |

That is against the 2.5 estimate and the 3.5 hard cap, which was never approached.

**Deviations:**
1. Evidence is 2.62 MB, against the 2.5 MB target. The encoding is compact and lossless at the decision thresholds,
   checked against every verdict. The Welch comparator p is kept for the (c) cells only.
2. A report bug was found before the final export: an extended quantity was flagged with its n-4,000 rate. It was
   fixed; flags use the extension's rate.

**Operations:**
* Every waiter was pinned from its first line, and every process was stopped or targeted by explicit PID only.
* One near-miss: a read-only `ps | grep` listing, run after the diagnostic chains had already exited, used an empty
  PID pattern and listed other workstreams' unrelated waiter loops. Nothing was signalled. Launches are now gated on
  a verified PID.

## 12. Reproduction

* Code:
  * runs: 6b6044cca (frozen `code-6b6044cca`);
  * diagnostic: 56853bf31;
  * report and evidence: c6/stat-1 HEAD.
* Banks: round 2 (`r2/a2bank`).
* Commands:

```
python -m crucible6.statval.p4_sim run --out R4 --bank-dir R2/a2bank --cells <name ...> [--ext]
python -m crucible6.statval.p4_diag run --out R4 --bank-dir R2/a2bank --cells <name ...>
python -c "from crucible6.statval.p4_report import report; report(R4, evidence=...)"
```

* Evidence: `evidence/raw/STAT-P3-R4-20261209/` with SHA256SUMS.
  * `records_p4.npz` holds, per cell, the p counts over |PI| plus the sign, CI-side, floor and coverage bits. It
    reproduces every verdict under every floor reading (checked at export).
  * `p4_results.json` is minified.
* Tests: `tests/test_statval_p4.py` (23).
