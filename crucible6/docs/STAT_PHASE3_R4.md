# Phase 3 contrast redesign: validation of the seed-level rule (WS-STAT round 4)

Status: **PRE-SPECIFICATION**, committed before any run. DEVELOPMENT data only.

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
