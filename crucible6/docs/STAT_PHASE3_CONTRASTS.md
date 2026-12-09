# Phase 3 primary contrasts: size, false equivalence, power and the confirmation design (WS-STAT round 3)

Status: **ROUND 3 DONE: NOT VALIDATED** (11 of 28 primary cells VIOLATED; section 12). Sections 1-7 are the
pre-specification, committed before any run (ca6dee20d). Sections 3c, 3c' and 3d record the lead's rulings and the
additions before their results. Sections 11-14 are the results. DEVELOPMENT data only.
Author: WS-STAT, independent of WS-P3, who wrote the draft.

The subject is `docs/PHASE3_PREREG_DRAFT.md` revision 2 (origin/c6/p3-1 2bc80ab76), sections 1.3, 1.4, 5.3-5.5 and 11.
The brief is the lead's round-3 GO: items (a)-(d) below.

**Budget.** The cap is HARD (lead, after round 2's overrun). This document estimates the cost (section 7). The
estimate goes to the lead before anything runs, and nothing runs before the lead's OK.

## 1. What is tested (exactly as drafted, by import where code exists)

**The primary contrast of draft 1.4, per type t and competitor X.**

The estimates:

```
gain[a,s,w,k] = y[a,s,w,k] - y[a,s,w,0]          A[a,s,w] = sum_k lambda_k gain[a,s,w,k]     lambda = (0.1615, 0.3385, 0.3385, 0.1615)
delta = mean A[CAM] - mean A[X]                  delta_k = mean gain[CAM,.,.,k] - mean gain[X,.,.,k]
```

The bootstrap and p-values:
* Each quantity (A, gain_1..gain_4) is resampled by its own call
  `evalx.l1a2.hierarchical_replicates({"cam": M_cam, "x": M_x}, 10_000, stream)`.
  * The function is imported, not re-implemented.
  * stream = `crucible6/G3-P3-A2-elementary-discovery-v1/contrast/v1/<t>/cam-vs-<X>` with a per-experiment suffix,
    the same for every quantity, so delta and each delta_k share world and seed draws, as drafted.
* p_le and p_ge as drafted; p_two = min(1, 2 min(p_le(delta, 0), p_ge(delta, 0))).
* p_TOST(q) = max(p_le(q, -0.05), p_ge(q, +0.05)); p_ND = max over (delta, delta_1..delta_4) of p_TOST.
* CI95 = the [2.5, 97.5] percentiles.

The floor:
* An arm learns detectably iff, at some k, its own CI95 lower bound of G_hat[a, k] is > 0 AND G_hat[a, k] >= m*.
* AT FLOOR iff neither arm does.

The verdicts (draft 1.4.4):
* NOT ANSWERED (floor) overrides everything.
* FASTER: Holm-adjusted p_two < 0.05, CI95 lo > 0, and at least 4 of 5 CAM seeds with mean_w A > A_hat[X].
* SLOWER: the mirror of FASTER.
* NO DIFFERENT: Holm-adjusted p_ND < 0.05 and neither FASTER nor SLOWER.
* "FASTER / SLOWER within the margin" when both a directional verdict and the equivalence test pass.
* INCONCLUSIVE otherwise.
* **Holm runs within F1** (A2-intake x 3 competitors: over the 3 p_two, and separately over the 3 p_ND), with
  `evalx.l1a2.holm` imported.

**The decision code.** The contrast decision is NOT yet in the repository (the draft is unbuilt). WS-STAT implements
it in `statval/p3_contrast.py`, transcribed from draft 1.4.2-1.4.4. A test pins every definition above on hand-made
replicate vectors. The Phase 3 build should import this module or be tested equal to it; I propose that to the lead.

**m\***, the floor threshold.
* Draft provisional value: 0.15.
* Round 2 gives the D3 power at W 64, S 5, kappa 4 at 2x and 4x the margin only (A4: 8-19% and 58-93%), so m* is
  not yet located.
* (d) adds W-64 D3 power cells at k = 5 and 6 (0.25, 0.30) to place m* (the 80% point of the A4 curve) per type.
* Floor-dependent rates are reported for m* in {0.15, measured m*(t)}. The simulation records G_hat and its CI95
  lower bound, so the floor can be applied after the run for any m*, at no cost.

## 2. The generative model (real A v2 banks, no new rollouts)

Banks: round 2's Family A v2 banks (`/workspace/crucible6-runs/stat/r2/a2bank`, evidence STAT-C6SCI3-A2-20261209).
**No new rollouts.** Every curve is built from real per-(world, slot, episode) outcomes:
* the reference-v2 competent outcomes O2;
* the random-policy pools R.

**Arms and checkpoints.** Each arm a has 5 seeds and checkpoints k = 0 (initial weights) to 4 (1e5, 3e5, 1e6, 3e6).
* **Every (arm, seed, checkpoint) evaluation is a separate draw.** It covers E = 4 episodes x 2 agents on each of W
  worlds. An agent-episode is competent with probability pi (its outcome is a uniformly drawn reference-v2 episode
  outcome of that (world, slot)); otherwise it is a random-pool outcome. Episode draws are independent across
  arms, seeds and checkpoints: no CRN (draft 1.4.1).
* **Worlds:** one draw of W worlds (with replacement from the bank) is shared by every arm and checkpoint, as on
  the sealed block F_t.
* **Learned competence:** pi[a, s, k] = the Beta(x_ak kappa, (1 - x_ak) kappa) quantile at U[a, s].
  * U[a, s] ~ U(0, 1) is fixed per seed across k, so a good seed stays good (comonotone).
  * kappa = inf gives pi = x_ak.
* **Initial weights:** pi0[a, s] ~ Beta(x_f kappa_f, (1 - x_f) kappa_f), independent of U.
  * Default x_f = 0: chance level, independent episodes.
  * **FH-type:** x_f = 0.05, kappa_f = 4. Its seed noise enters the gain with coefficient 1, as REV noted.
* **Profiles.** A profile is the arm's population gain g_ak = E y_k - E y_0, in caused-rate units. Then
  x_ak = x_f + g_ak / (o - r), with o and r the bank's reference-v2 and random means, so every truth (delta, delta_k)
  holds exactly by construction. A test checks this against simulation.

Named profiles (gain at 1e5, 3e5, 1e6, 3e6):

| name | gains | meaning |
|---|---|---|
| F0 | 0, 0, 0, 0 | no learning (the floor) |
| P1 | 0, 0, 0.05, 0.10 | moderate, late |
| P2 | 0.05, 0.10, 0.20, 0.20 | strong |
| L3(d) | 0, 0, 0, d | late-only at 3e6 |
| L2(d) | 0, 0, d, d | from 1e6 |
| C(d) | d, d, d, d | constant |

**Not modelled** (stated as limits):
* seed x world interaction;
* a learner whose competent outcomes differ from reference v2's;
* chance behaviour other than the random policy;
* correlation between a seed's initial weights and its learning.

## 3. Cells

F1-family cells simulate CAM and three competitors (Holm exact). Two-arm cells simulate CAM and one X (one contrast).
Every cell uses W = 64, S = 5 and E = 4, the registered design, unless stated.

**(a) Size under equal truth, and the equivalence test at its boundary (A2-intake, F1 families, n = 1,000 each).**

| cell | profile, all arms | kappa | initial weights | quantity | bar |
|---|---|---|---|---|---|
| a1 | P1 | inf | chance | P(FASTER or SLOWER) per contrast and per family | 5% |
| a2 | P1 | 4 | chance | same | 5% |
| a3 | P2 | 4 | chance | same | 5% |
| a4 | P2 | 4 | FH, all arms | same | 5% |
| a5 | P2 | 4 | FH for CAM only | same | 5% |
| a6 | F0 | 4 | chance | P(NOT ANSWERED); P(FASTER / SLOWER / NO DIFFERENT) | 5% for the directional verdicts |
| a7 | CAM P2 + 0.05 at every checkpoint; competitors P2 | 4 | chance | P(NO DIFFERENT) at a true difference of exactly the margin, per contrast and Holm family | 5% |
| a8 | as a7 | inf | chance | same | 5% |

**The other types** (thermal, ignition, mixing, catalysis; F2, two-arm cells, n = 1,000 each):
* a3' (P2, kappa 4);
* a6' (F0, kappa 4);
* a7' (the boundary, kappa 4).

Per contrast, also reported: the unadjusted P(p_two < 0.05) and P(p_ND < 0.05), i.e. validity of the p-values that
Holm relies on.

**(b) NO DIFFERENT under late learning (A2-intake, two-arm cells, kappa 4, n = 1,000 each).**
* Competitor at F0 and CAM at L3(d) for d in {0.05, 0.10, 0.15, 0.20}; CAM at L2(0.10).
* Both arms at P1 and CAM at P1 + L3(d) for d in {0.05, 0.10, 0.20}.
* Reported: P(NO DIFFERENT), P(NOT ANSWERED) for m* in {0.15, m*(intake)}, and P(INCONCLUSIVE).
* Bar: P(NO DIFFERENT) <= 5% for d >= 0.05, i.e. a true difference at or above the margin at some checkpoint.
* The "neither learns" floor rate is cell a6.

**(c) Contrast power (A2-intake, two-arm cells, n = 500 each).**
* CAM at C(d) or at P1 + C(d), against a competitor at F0 or P1 respectively, for d in {0.10, 0.20} (2x, 4x the
  margin) and kappa in {inf, 4}: 8 cells.
* Other types: CAM at C(d) against F0, kappa 4, d in {0.10, 0.20}: 8 cells.
* Reported: P(FASTER), P(NOT ANSWERED), P(INCONCLUSIVE).

**(d) The confirmation design (all five types; round 2's D3 code path, `a2_eval.run_unit`, unchanged).**
* D3 per-claim power for model A4 (M2, kappa 4, S 5, E 4, frozen as R1) at W in {96, 128}, k in {2, 4}, and at
  W 64 for k in {5, 6} (for m*).
* 600 subsamples per cell; the first 250 compute every check, then the verdict-preserving short cut applies.
* **Confirmed-discovery probability** of the per-type rule (first VERIFIED of the 4 checkpoints, confirmed on an
  independent fresh-seed, fresh-world replicate): P = (1 - (1 - pi)^4) pi under independence, where pi is the
  per-claim power.
* The formula is checked against round 2's W-64 family recombination (1.0-9.5% at 2x, 57-92.5% at 4x).
* **Bank caveat:** thermal and ignition banks hold 256 worlds per split, so W = 128 draws half the bank per
  subsample. Their W-128 rows are labelled plug-in-limited.
* **Phase 3 cost of a larger W.** I report the sealed-block evaluation cost scaling (linear in W for verification),
  from the draft's 4.4 table. I do not re-estimate training.

## 3c. Additions after the lead's approval (ca6dee20d), before any run

The text above is unchanged. These additions come from two lead messages; none changes a cell, a bar or a decision
rule.

1. **The cross-test API** (lead: WS-P3B implements the decision independently; the two must agree on shared fixtures).
   * Entry point: `statval.p3_contrast.evaluate_family(y, m_star, *, resamples=10_000, suffix="", alpha=0.05)`.
     * y is `{type: {arm: [5, W, 5]}}`, caused rates at the initial weights and the 4 claim checkpoints.
     * Returns `{"<type>/cam-vs-<X>": record}` with the verdict, the Holm-adjusted p-values and every statistic.
   * Fixtures: `tests/data/statval_p3_contrast_fixtures.json.gz`, 8 families. Every verdict occurs, plus a case
     decided only by the 4-of-5 seed rule and a case decided only by Holm.
   * Comparison policy, stated in the file:
     * verdicts, flags and seed counts exactly;
     * p-values within 5 / (B + 1);
     * estimates and CI bounds within 1e-9.
2. **A finding while building the fixtures: ties under the draft's inclusive p-values.**
   * Caused rates are counts out of 8, so AUC replicate deltas can hit exact rational ties at 0 or +-0.05. p_le and
     p_ge count ties.
   * A different floating summation order of sum_k lambda_k gain_k moves such a tie by one bit. It changed a fixture
     p_two by 2 / (B + 1); no verdict changed. `gain @ lambda` and `numpy.einsum` agree exactly.
   * The same applies to "CI95 lo > 0" when a percentile lands on a tie.
   * **The lead's ruling (applied before the runs).** Every weighted sum over checkpoints uses correctly rounded
     summation (`math.fsum`, k ascending). Bootstrap p-values count ties inclusively with an absolute tolerance of
     1e-12: q* <= c + 1e-12, or q* >= c - 1e-12.
     * `p3_contrast.py` and the fixtures follow the ruling; the cross-test now expects exact p-value agreement. A
       test shows that even naive summation orders then reproduce every fixture p-value exactly.
     * The AUC lattice spacing, 1 / (80,000 S W), is far above 1e-12, so the tolerance never merges distinct
       values.
     * The CI comparisons ("CI95 lo > 0", the floor's "lo > 0") have no tolerance under the ruling. With fsum they
       are bit-identical across implementations.
   * **Restart.** Runs launched at a91d7084f under the pre-ruling definitions ran under 2 minutes (0.057 CPU-h,
     counted in the budget). They were stopped and their chunks moved to `r3/discarded/`; every reported number comes
     from the re-run under the ruling.
3. **The FH-structure multiplicity family** (WS-REV REV_C6SCI3_A2 nice-to-have; the lead's item 2, only within the
   7.0 CPU-h hard stop). Module `statval/a2_fh.py`.
   * Model: round 2's FH-A_k4_E4 at the boundary (binding learner-like frozen control, kappa_f 4, E 4), evaluated by
     the FULL DISC_D3 v3 rule (round-2 harness, verdict-preserving short cut). The frozen control's LFC reading is
     recorded as well.
   * Per arm and type:
     * K = 4 claims share worlds and every control table, including the frozen table (draft 1.4.1 reuses it at
       every checkpoint); the candidate is redrawn per checkpoint;
     * a fresh draw of everything is the confirmation.
   * 1,000 families x 5 types; labels `crucible6/statval/p3/v1/fh-family/<type>/<f>`.
   * Reported for both claim definitions (full-rule VERIFIED, and the frozen-LFC pass that REV's bound uses):
     * per-claim rate;
     * per-type first-VERIFIED rate;
     * per-arm base and per-type-confirmation FWER with Clopper-Pearson intervals;
     * the 6-arm independence upper bound.
   * Pilot: 0.03-0.05 CPU-s per evaluation, so about 0.3 CPU-h; boundary x equal to round 2's.
4. **REV's other nice-to-haves.**
   * The committed v3 equivalence test now compares every reproducibility and generalisation test field (p, Holm
     p, CI, pass, per-seed, world fraction, delta) and every vanish field, `intervened_excess_ci95_lo` included.
     It asserts that the vanish-INCONCLUSIVE path occurs.
   * Every new chunk records the evaluation code commit.
5. **REV's closure condition 1.** The 8 R3 extension records (8,000 each) are added to the round-2 evidence as
   `records_ext.npz` (165 KB), appended to SHA256SUMS; every file already listed keeps its bytes.

**Budget after the additions:** 5.9 + 0.3 = about 6.2 CPU-h; the hard stop stays 7.0.

## 3c'. CORRECTION (not a re-specification): lambda is the exact trapezoid weights

* **Finding.** WS-P3B's independent transcription agreed with `p3_contrast` bit for bit on every fixture field except
  the AUC estimate and its CI.
* **Cause.** I used the draft's printed 4-decimal lambda = (0.1615, 0.3385, 0.3385, 0.1615). P3B used the draft's
  definition.
* **The lead's ruling: the definition governs.** lambda is the trapezoid rule on log10(n) over (1e5, 3e5, 1e6, 3e6),
  normalised to sum 1, computed in double precision (`p3_contrast.trapezoid_lambda`):
  (0.16150375373557727, 0.3384962462644227, 0.3384962462644227, 0.16150375373557727).
* **What changed.** `p3_contrast` uses these values (API `statval-p3-contrast/v2`). The fixtures are regenerated and
  record lambda.
  * Against the old fixtures, every verdict, flag, seed count and p-value is identical.
  * The AUC estimate moves by at most 6.5e-7 and a CI bound by at most 8.1e-7.
* **Round-3 cells stand as computed.** The round-3 runs used the printed lambda (code e43ed56cc, and 59b39cce5 for the
  diagnostic). The weights differ by at most 3.8e-6, which moves an AUC value by less than 1e-6 caused-rate units.
  * A verdict could change only where an AUC bootstrap replicate or CI bound lies within 1e-6 of 0 or +-0.05. On the
    fixtures this never happened.
  * Even a few such flips per 1,000 experiments could not move a classification. The VIOLATED cells sit at
    11.5-18.1% against the 5% bar. The HOLDS cells are at most 0.2%, with an upper bound of at most 0.72%.

## 3d. The lead's ruling during the run, and a POST-HOC DIAGNOSTIC (recorded before its results exist)

**What triggered it.** The first completed pre-specified cells classified the directional size VIOLATED under kappa 4:
* intake a2 (F1): 12.0% [10.1, 14.2] per family;
* thermal a3p: 11.6% [9.7, 13.8];
* ignition a3p: 11.9%.

These cells and their VIOLATED verdicts are reported exactly as they come out.

**The lead's ruling** (recorded by the lead): the drafted primary contrast (the hierarchical bootstrap with 5 seeds per
arm) is NOT fit for registration. The Phase 3 contrast will be redesigned around seed-level inference:
* seeds are the independent replication unit for a learning-speed comparison;
* worlds are shared, fixed design points.

The redesign is pre-specified in the draft and re-validated by WS-STAT (round 4) before registration. The hand-back
recommends which test to adopt, with reasons: size, power, the minimum attainable p under Holm over 3, and robustness
to the FH structure.

**POST-HOC DIAGNOSTIC: outside the pre-specification. It informs a redesign and validates nothing.** Approved by the
lead (about 0.3 CPU-h within the 7.0 hard stop). Module `statval/p3_remedy.py`.
* Each experiment of a chosen cell is regenerated exactly from its deterministic label. This is generation only; the
  regenerated AUC estimate must equal the stored one bit for bit.
* The regenerated data are joined to the stored bootstrap statistics.
* Variants of the directional decision (no floor):
  * the drafted rule;
  * the drafted rule with 5 of 5 seeds;
  * the drafted rule with Holm at alpha 0.01;
  * an exact two-sided permutation test over the 252 seed re-assignments of the per-seed, world-averaged AUC, with
    and without the 4-of-5 seed rule;
  * Welch's t on the same 5 + 5 values, with and without the seed rule;
  * an APPROXIMATE few-seed-corrected bootstrap: stored CI half-width / 1.96 x sqrt(5/4), with t on the
    Welch-Satterthwaite df.
* Cells:
  * size: intake a2, a3, a4, a5 (a4 and a5 are the FH structures) and a3p for thermal, ignition, mixing, catalysis;
  * power: every kappa-4 power cell.
* (b), (c) and (d) still run as pre-specified. They are not moot:
  * (b) tests the checkpoint-TOST structure, which any redesign keeps;
  * (c) is the power baseline the diagnostic compares against;
  * (d) concerns the D3 confirmation, not the contrast.

## 4. Decision rules

* **Primary cells** (a1-a8, a3', a6', a7', and (b) at d >= 0.05) are classified by Clopper-Pearson 95% against their
  bar: HOLDS iff hi <= bar; VIOLATED iff lo > bar; UNRESOLVED otherwise.
* **Extension (the only one).** An UNRESOLVED primary cell is extended once to n = 3,000 on an independent stream
  (labels `.../ext/...`) and classified on the extension alone.
  * At most 3 cells may be extended, within the extension line of section 7.
  * If more cells need it, they are reported UNRESOLVED and the lead is asked before anything further runs.
* **Infeasible cells** (a profile whose x_ak falls outside [0, 1] for a bank) are reported, not run.
* **Overall:** the drafted contrast rule is VALIDATED in this scope iff every primary cell HOLDS. A VIOLATED cell
  names the failing verdict path (directional or equivalence) and the structure that breaks it.
* (c) and (d) are reported; they carry no bar.

## 5. Scope of a validation, if it holds

* The draft revision 2 contrast rule at W 64, S 5, E 4 on Family A v2 under DISC_D3 v3 attribution;
* the learning-curve structures of section 2;
* the bank's world distribution.

Not covered:
* real learners' curve shapes beyond the profiles;
* CAM's object-path specifics, other than E = 4;
* the secondary contrasts.

## 6. Reproducibility and isolation

* Code: `src/crucible6/statval/p3_contrast.py` with tests (`tests/test_statval_p3.py`).
* Labels:
  * experiment RNG `crucible6/statval/p3/v1/<type>/<cell>/<i>`;
  * bootstrap streams as in section 1, with suffix `/statval-p3-<cell>-<i>`.
* Atomic chunk files are resumable; the frozen code is exported per run.
* Runs on CPUs 34 and 35, one process each, taskset outside every wrapper. CPUs 90 and 91 stay idle, which avoids
  hyperthread inflation of CPU-h.
* Evidence: compact int8 / float16 records and the report, under 1 MB.

## 7. Budget estimate (measured unit costs; HARD cap)

**Unit costs.** One `hierarchical_replicates` call (2 arms, B 10,000) takes 0.042 s at W 64 (0.062 at W 96, 0.083 at
W 128), measured on one idle core. One contrast is 5 calls, about 0.21 s.

| item | experiments | cost per experiment | CPU-h |
|---|---|---|---|
| (a) A2-intake, 8 F1 cells | 8 x 1,000 | 0.70 s (3 contrasts + generation) | 1.56 |
| (a) other types, 3 cells x 4 types | 12 x 1,000 | 0.25 s | 0.83 |
| (b) late learning, 8 cells | 8 x 1,000 | 0.25 s | 0.56 |
| (c) power, 16 cells | 16 x 500 | 0.25 s | 0.56 |
| (d) D3 power | W 96, 128 x k 2, 4 x 5 types (20 cells) + W 64 k 5, 6 x 5 types (10 cells), 600 each | 0.09-0.21 s | 0.75 |
| **subtotal** | | | **4.26** |
| contention / estimate margin (x 1.15; 2 processes on separate physical cores) | | | 0.64 |
| tests, timing and development | | | 0.30 |
| extensions (at most 3 cells) | | | 0.70 |
| **total** | | | **about 5.9 CPU-h** |

* Wall time is about 3 h on 2 CPUs.
* **Stop rule:** I track the measured CPU after each part. If the projection crosses 7.0 CPU-h I stop and ask the
  lead before continuing.

## 11. Results (code e43ed56cc; runs 15:26-17:33Z, 2026-12-09; report `r3/report/p3_results.{json,md}`)

Scope: draft revision 2 section 1.4 contrast, with the lead's tie ruling, at W 64, S 5, E 4, B 10,000, on round 2's
Family A v2 banks. Rates are in %, with Clopper-Pearson 95% intervals.

### 11.1 (a) Contrast size: VIOLATED under seed heterogeneity

Classification reading: the rule without the floor, which bounds every m*. The bar is 5% per family.

| cell | structure (truth delta = 0 unless stated) | directional, per family | per contrast (x0) | class |
|---|---|---|---|---|
| intake a1 | F1, P1, kappa inf | 0.10 [0.00, 0.56] | 0.00 | HOLDS |
| intake a2 | F1, P1, kappa 4 | 12.0 [10.1, 14.2] | 5.4 | VIOLATED |
| intake a3 | F1, P2, kappa 4 | 15.7 [13.5, 18.1] | 7.2 | VIOLATED |
| intake a4 | F1, P2, kappa 4, FH initial weights on every arm | 18.1 [15.8, 20.6] | 8.5 | VIOLATED |
| intake a5 | F1, P2, kappa 4, FH on CAM only | 16.8 [14.5, 19.3] | 9.8 | VIOLATED |
| intake a6 | F1, F0 (nobody learns) | 0.10 [0.00, 0.56] | 0.00 | HOLDS |
| thermal / ignition / mixing / catalysis a3p | pair, P2, kappa 4 | 11.6 / 11.9 / 11.8 / 11.5 | same | VIOLATED (all 4) |
| a6p, all 4 types | pair, F0 | 0.0-0.2 | | HOLDS (all 4) |

The equivalence side at a true difference of exactly the margin (bar: P(NO DIFFERENT) <= 5%):

| cell | per family | class |
|---|---|---|
| intake a7 (kappa 4) / a8 (kappa inf) | 0.00 [0.00, 0.37] / 0.00 | HOLDS |
| a7p, all 4 types | 0.0-0.1 | HOLDS |

Notes:
* FASTER and SLOWER occur about equally.
* Unadjusted p_two < 0.05 occurs in 10.8-14.1% of contrasts.
* The floor at m* 0.15 removes few of these verdicts. Intake a2's family rate falls to 9.0%; a3 and a4 are unchanged,
  because P2 profiles reach a gain of 0.20.
* No primary cell was UNRESOLVED, so no extension ran.

### 11.2 (b) NO DIFFERENT under late learning: the TOSTs fail under skewed seed heterogeneity; the floor holds the line

All cells are A2-intake pairs at kappa 4, the competitor flat (F0) or both arms at P1. The truth at the 4 checkpoints is
shown; every cell has a true difference at or above the margin at some checkpoint. The bar is P(NO DIFFERENT) <= 5%.

| cell | truth delta_k | NO DIFFERENT, no floor (class) | with the floor at m* 0.15: ND / NOT ANSWERED / INCONCLUSIVE / FASTER | m* measured (0.243): NOT ANSWERED |
|---|---|---|---|---|
| L3 0.05 | 0, 0, 0, 0.05 | 35.4 [32.4, 38.5] VIOLATED | 0 / 973 / 15 / 12 | 999 |
| L3 0.10 | 0, 0, 0, 0.10 | 6.7 [5.2, 8.4] VIOLATED | 0 / 825 / 52 / 123 | 983 |
| L3 0.15 | 0, 0, 0, 0.15 | 0.9 [0.4, 1.7] HOLDS | 0 / 580 / 68 / 352 | 909 |
| L3 0.20 | 0, 0, 0, 0.20 | 0.4 [0.1, 1.0] HOLDS | 0 / 293 / 56 / 651 | 731 |
| L2 0.10 | 0, 0, 0.10, 0.10 | n 1,000: 4.3 [3.1, 5.8] UNRESOLVED; extension (n 3,000, independent stream): **5.87 [5.05, 6.77] VIOLATED** | 0 / 790 / 9 / 201 (extension: 0 / 2401 / 52 / 547 of 3,000) | 970 |
| P1+L3 0.05 | 0, 0, 0, 0.05 (both arms learn) | 0.6 [0.2, 1.3] HOLDS | 0 / 425 / 473 / 83 | 884 |
| P1+L3 0.10 | 0, 0, 0, 0.10 | 0.1 [0.0, 0.6] HOLDS | 0 / 214 / 626 / 141 | 692 |
| P1+L3 0.20 | 0, 0, 0, 0.20 | 0.0 [0.0, 0.4] HOLDS | 0 / 31 / 674 / 291 | 267 |

**Mechanism.**
* A late-only gain of 0.05 at 3e6 under kappa 4 is a highly skewed seed distribution: competence Beta(0.21, 3.79). Most
  seeds are near 0 and an occasional seed is large.
* With 5 seeds, the sample usually misses the large seed. The bootstrap then concentrates below the true 0.05, and
  the TOST at 3e6 passes.
* The intersection-union structure (the AUC TOST plus every checkpoint TOST) is right. Its per-checkpoint bootstrap
  inherits the same few-seed failure as the directional test.

**With the drafted floor** (m* 0.15, or the measured m*), NO DIFFERENT never occurs in any (b) cell: 0 of 1,000. These
outcomes become NOT ANSWERED, so the floor rule is what prevents false equivalence here. The floor also makes real
late learning unanswerable most of the time: at m* 0.243 even a 0.20 late gain is NOT ANSWERED in 73%.

### 11.3 (c) Contrast power and the floor's cost

Reported, with no bar. The table gives P(FASTER, including within the margin) for contrast x0, in %, under three
readings: without the floor / with the floor at m* 0.15 / with the floor at the measured m* (n 500).

| cell (CAM vs competitor) | kappa | true AUC delta | no floor | m* 0.15 | measured m* | NOT ANSWERED at 0.15 / measured (of 500) |
|---|---|---|---|---|---|---|
| intake C 0.10 vs F0 | inf | 0.10 | 100 | **0.0** | 0.0 | 500 / 500 |
| intake C 0.20 vs F0 | inf | 0.20 | 100 | 100 | **0.0** | 0 / 500 |
| intake P1+C 0.10 vs P1 | inf | 0.10 | 100 | 100 | 0.0 | 0 / 500 |
| intake P1+C 0.20 vs P1 | inf | 0.20 | 100 | 100 | 100 | 0 / 0 |
| intake C 0.10 vs F0 | 4 | 0.10 | 78.8 | 18.0 | 2.4 | 406 / 488 |
| intake C 0.20 vs F0 | 4 | 0.20 | 99.8 | 74.0 | 32.2 | 130 / 339 |
| intake P1+C 0.10 vs P1 | 4 | 0.10 | 45.4 | 42.0 | 23.4 | 111 / 337 |
| intake P1+C 0.20 vs P1 | 4 | 0.20 | 82.8 | 81.8 | 65.2 | 9 / 137 |
| thermal / ignition / mixing / catalysis C 0.10 vs F0 | 4 | 0.10 | 99.8 / 100 / 94.6 / 96.2 | 11.4 / 11.4 / 22.0 / 21.2 | 2.6 / 2.4 / 2.4 / 2.0 | 388-443 / 487-490 |
| same, C 0.20 | 4 | 0.20 | 100 (all) | 90.2 / 89.2 / 74.8 / 73.2 | 68.2 / 69.4 / 26.6 / 31.2 | 49-134 / 153-367 |

**Reading.**
* The "no floor" powers belong to a test whose size is about 12-18% (11.1). They are not achievable at a valid size.
* **The floor is defined by an absolute threshold, m*.** A contrast is NOT ANSWERED whenever neither arm's gain
  reaches m*, however precisely the difference is resolved. At kappa inf a constant advantage of 0.10 over a
  non-learner (CI half-width 0.017) is NOT ANSWERED in 100% of cases at m* 0.15.
* At the measured m* (0.18-0.25), FASTER against a non-learner at 2x the margin falls to 2.0-2.6%.
* The floor thus removes most answerable contrasts below m*. That is the price of the protection it gives in 11.2.
* Precision under learning (kappa 4, mean CI95 half-width of delta, which the bootstrap itself understates by about
  10%): intake 0.087-0.140, thermal and ignition 0.061-0.085, mixing and catalysis 0.084-0.120. This replaces the
  draft 5.4 figures (0.041-0.048 for intake), which were Phase 2's null-like precision.

### 11.4 (d) The confirmation design and m*

**m\*** is the effect at which the W-64 D3 per-claim power of round 2's A4 model (M2, kappa 4, S 5, E 4) reaches 80%,
linearly interpolated over k x margin. It uses k 1, 2, 4 from round 2 and k 5, 6 from this round:

| type | power at k 1 / 2 / 4 / 5 / 6 | m* |
|---|---|---|
| intake | 0.6 / 8.9 / 58.1 / 83.5 / 92.8 | **0.243** |
| thermal | 1.0 / 16.7 / 92.6 / 99.7 / 99.8 | **0.183** |
| ignition | 0.7 / 19.0 / 92.0 / 99.7 / 99.8 | **0.184** |
| mixing | 0.6 / 8.4 / 61.7 / 81.2 / 96.0 | **0.247** |
| catalysis | 1.1 / 8.7 / 68.6 / 89.2 / 97.8 | **0.228** |

The draft's provisional m* of 0.15 is below the instrument's 80% resolution on every type.

**W sensitivity.** The table gives the per-claim power at 2x / 4x the margin, then the per-type confirmed-discovery
probability (1 - (1 - pi)^4) pi, in %. Round 2's family recombination at W 64 is in brackets.

| type | W 64 | W 96 | W 128 |
|---|---|---|---|
| intake | 8.9 / 58.1; 2.8 [1.0] / 56.3 [57.0] | 8.0 / 60.5; 2.3 / 59.0 | 10.0 / 64.0; 3.4 / 62.9 |
| thermal | 16.7 / 92.6; 8.7 [9.5] / 92.6 [92.5] | 18.3 / 93.2; 10.2 / 93.2 | 22.2 / 94.5; 14.0 / 94.5 |
| ignition | 19.0 / 92.0; 10.8 [8.5] / 92.0 [90.5] | 23.5 / 95.0; 15.5 / 95.0 | 26.2 / 95.0; 18.4 / 95.0 |
| mixing | 8.4 / 61.7; 2.5 [2.0] / 60.4 [65.0] | 8.8 / 64.2; 2.7 / 63.1 | 9.5 / 67.0; 3.1 / 66.2 |
| catalysis | 8.7 / 68.6; 2.7 [1.5] / 67.9 [69.0] | 9.5 / 69.2; 3.1 / 68.5 | 10.0 / 68.7; 3.4 / 68.0 |

Cost of a larger W (draft 4.4 basis: D3 scoring and sealed-block generation scale linearly in W; training does not
change):
* W 96: +43 CPU-h expected, +224 at the every-check upper bound, +66.5 conditional CAM confirmation scoring;
* W 128: twice those.

**Reading.**
* Larger W buys little. Seed heterogeneity (kappa 4, S 5) dominates the D3 verdict's variance, so more worlds barely
  move the power.
* At 4x the margin, W 128 gains 0-7 points.
* At 2x the margin, confirmed discovery stays at or below 18% at any W.
* The design lever is seeds, not worlds. I recommend W = 64.

### 11.5 FH-structure multiplicity family (REV nice-to-have; lead's item 2)

Setup: 1,000 arms x 5 types. FH-A_k4_E4 at the boundary. Each arm has K = 4 claims sharing worlds and every control
table (the frozen table included), plus a fresh confirmation draw.

| claim definition | per-claim (pooled over 4,000) | first VERIFIED per type | base: any VERIFIED per arm | per-type fresh-seed confirmation, per arm | 6 arms (independence upper bound) |
|---|---|---|---|---|---|
| full DISC_D3 v3 rule | 1.80-3.08 | 6.7-11.0 | 36.3 [33.3, 39.4] | **1.20 [0.62, 2.09]** (12/1000) | 7.0 [3.7, 11.9] |
| frozen-LFC reading (REV's bound basis) | 3.17-3.95 | 11.5-13.8 | 46.9 | 2.50 [1.62, 3.67] (25/1000) | 14.1 [9.4, 20.1] |

Reading:
* The measured LFC figure agrees with REV's analytic bound (<= 1.5-2.3% per arm; about 13% across 6 arms).
* Under the full rule that Phase 3 applies, the per-arm FWER is 1.2% [0.6, 2.1]. It replaces the bound for the FH
  structure; the A4 structure gave 0/250 [0, 1.46].
* Without confirmation, 36% of null arms at FH would carry an unconfirmed VERIFIED claim. That is why confirmation is
  mandatory.
* The per-claim intervals pool 4 claims that share one frozen table, so they are somewhat too narrow. The per-arm
  and per-type figures are per family and are not affected.


### 11.6 POST-HOC DIAGNOSTIC (outside the pre-specification; informs a redesign, validates nothing)

Setup:
* Same experiments, regenerated exactly; every row is checked bit-equal on the AUC estimate.
* Directional decision without the floor; Holm 0.05 within the family.
* Size is per family at a true delta of 0. Power is P(FASTER) for x0.
* The seed rule never bound for the permutation test or Welch: the rates with and without it are identical.

| cell | drafted | drafted, 5 of 5 seeds | drafted, alpha 0.01 | **exact permutation** | Welch t | few-seed-corrected bootstrap (approx.) |
|---|---|---|---|---|---|---|
| **size** intake a2 (P1) | 12.0 | 9.1 | 4.6 | **5.1 [3.8, 6.7]** | 0.6 | 0.2 |
| intake a3 (P2) | 15.7 | 10.1 | 8.2 | **5.0 [3.7, 6.5]** | 2.4 | 2.3 |
| intake a4 (P2, FH every arm) | 18.1 | 15.3 | 9.5 | **5.2 [3.9, 6.8]** | 2.7 | 2.5 |
| intake a5 (P2, FH on CAM only: unequal variance) | 16.8 | 12.0 | 8.6 | **4.2 [3.0, 5.6]** | 2.2 | 2.1 |
| thermal / ignition / mixing / catalysis a3p | 11.5-11.9 | 4.3-7.6 | 4.9-6.0 | **4.6 / 5.6 / 5.0 / 5.3** | 2.4-4.9 | 2.4-4.0 |
| **power** intake C 0.10 vs F0 | 78.8 | 58.6 | 63.4 | **69.0** | 18.0 | 15.2 |
| intake C 0.20 vs F0 | 99.8 | 90.2 | 98.4 | **97.6** | 52.8 | 52.6 |
| intake P1+C 0.10 vs P1 (both learn) | 45.4 | 24.0 | 32.2 | **29.6** | 12.0 | 12.2 |
| intake P1+C 0.20 vs P1 | 82.8 | 62.8 | 70.8 | **67.4** | 42.8 | 43.0 |
| other types C 0.10 vs F0 | 94.6-100 | 77.2-97.8 | 87.2-100 | **86.4-100** | 18.0-56.2 | 17.4-53.0 |
| other types C 0.20 vs F0 | 100 | 96.4-100 | 100 | **99.4-100** | 49.0-96.6 | 51.2-96.0 |

**Reading.**
* Only the exact permutation test holds the nominal size everywhere: per family 4.2-5.6%, every interval covering 5%.
  That includes both FH structures and the unequal-variance cell a5.
* Welch and the approximate corrected bootstrap are valid but conservative (0.2-4.9%). They pay for it with power:
  at 2x the margin they reach 12-56%, where the permutation test reaches 30-100%.
* Neither patch of the drafted rule fixes it:
  * 5 of 5 seeds still gives up to 15.3%;
  * alpha 0.01 still gives up to 9.5%.
* The minimum two-sided permutation p is 2/252 = 0.0079.
  * Under Holm over 3, the family's smallest p must be <= 0.0167, so a rejection needs (almost) complete separation
    of the 5 CAM seeds from the 5 competitor seeds: p = 2/252 or 4/252. The smallest adjusted p is 0.024 < 0.05.
  * This discreteness is part of why the permutation test's power falls when both arms learn with heterogeneity
    (29.6% at 2x).

## 12. Verdict and recommendation

### 12.1 Verdict on the pre-specified cells: NOT VALIDATED

**11 of 28 primary cells are VIOLATED. 17 HOLD; none is unresolved after the single permitted extension.**

* **Directional size (FASTER/SLOWER), VIOLATED** in every kappa-4 cell where the arms learn:
  * F1 per family 12.0-18.1%; per contrast 5.4-9.8%;
  * pairs 11.5-11.9%.
* **HOLDS:**
  * every kappa-inf cell (0-0.1%);
  * every floor cell (0-0.2%);
  * the equivalence test at a constant true difference of exactly the margin (0-0.1%).
* **Cause.** With 5 seeds per arm, the hierarchical bootstrap sees about 4/5 of the between-seed variance and
  estimates it from very few seeds. The CI understates the SD of delta by about 10%. Under skewed heterogeneity the
  percentile bootstrap concentrates below the truth.
* **False equivalence under late learning: VIOLATED without the floor.**
  * Late-only margin difference: 35.4%; 0.10 late-only: 6.7%; L2 0.10: 5.87% at n 3,000.
  * With the drafted floor (m* 0.15 or measured), 0 of 1,000 in every (b) cell.
* **Per the lead's ruling**, the drafted contrast is not fit for registration. These results are the reason.

### 12.2 Recommendation for the seed-level redesign (to be validated in round 4)

**Adopt the exact seed-level permutation test** for FASTER/SLOWER.
* **The test.** Two-sided, over the C(10, 5) = 252 re-assignments of the 10 per-seed values (each seed's AUC averaged
  over the shared worlds): p = #{|d_perm| >= |d_obs| - 1e-12} / 252. Direction from the estimate; Holm within the
  family.

Why:
1. **Size.** It is the only candidate at the nominal size in every cell: per family 4.2-5.6%, with every
   Clopper-Pearson interval covering 5%.
   * It is exact by construction under the null that seed-level outcomes are exchangeable between arms, with the
     worlds as fixed design points (the lead's framing).
   * Welch and a few-seed-corrected bootstrap are valid but conservative (0.2-4.9%).
2. **Power.** Against a non-learning competitor at 2x the margin: 69-100%, where Welch reaches 18-56%. When both arms
   learn (intake P1 + C): 29.6% at 2x and 67.4% at 4x, against Welch's 12.0% and 42.8%.
3. **Minimum attainable p.** 2/252 = 0.0079. Under Holm over 3 (F1), the smallest adjusted p is 0.024 < 0.05, so F1
   can reject. A first rejection needs (almost) complete separation: p 2/252 or 4/252.
   **Problem for F2: Holm over 12 needs a smallest p <= 0.0042, below 2/252, so at S = 5 the permutation test can
   NEVER reject in F2.**
   * Options:
     * Holm per type over 3 within F2 (F2 is reported and not confirmatory);
     * Welch for F2 (continuous p, but conservative and weak);
     * S >= 6 seeds per arm (C(12, 6) = 924; minimum p 2/924 = 0.0022 < 0.0042).
   * This is a lead decision.
4. **FH robustness.** FH initial weights on every arm: 5.2%. FH on CAM only (unequal seed variance at equal mean):
   4.2%.
5. **The 4-of-5 seed rule** never bound once the permutation test rejected. It is redundant; keep or drop.

**Round 4 should validate, beyond the redesigned rule on these cells:**
* a stronger unequal-variance stress (for example kappa 2 against kappa 8 at equal mean): the permutation null assumes
  exchangeability;
* a seed-level interval that agrees with the test, for the CI-side condition and for reporting (permutation
  inversion for a shift, or Welch's t-interval);
* **a seed-level equivalence test.** 11.2 shows the bootstrap TOSTs share the few-seed failure, and under skewed late
  learning a seed-level TOST may fail too. The floor, or a requirement that both arms learn, may have to stay.

**Two further design points for the lead:**
* **The floor.**
  * Measured m* is 0.18-0.25 (above the provisional 0.15).
  * With an absolute m*, the floor makes precisely resolved differences below m* NOT ANSWERED: 100% for a constant
    0.10 advantage at kappa inf.
  * It is also what prevents the 11.2 false equivalence.
  * Consider defining "learns detectably" by the contrast's own seed-level test of the gain against 0, instead of the
    D3 MDE. Round 4 can test either definition.
* **Seeds, not worlds.** W 96 or 128 adds little D3 power (11.4) at +43 or +86 CPU-h expected. The binding constraint
  is S = 5 seeds: on the D3 verdict, on the contrast's size, and on the permutation test's resolution. Keep W = 64.
  If compute allows, S = 6 per arm fixes the F2 resolution problem; training scales with S.

### 12.3 REV_C6SCI3_A2 items and the FH figure for citation

* **Closure condition 1:** done (`records_ext.npz`, round-2 evidence).
* **Nice-to-haves:**
  * extended equivalence test: done; 5 of 5 configurations pass, with the vanish-INCONCLUSIVE path asserted;
  * code commit in chunk metadata: done;
  * FH family: measured (11.5).
* **For the Phase 3 scope text.** Per-type fresh-seed confirmation:
  * under the full v3 rule at the least-favourable frozen structure, per-arm FWER 1.2% [0.6, 2.1];
  * frozen-LFC reading 2.5% [1.6, 3.7], which agrees with REV's analytic bound;
  * across 6 arms the independence upper bound is 7.0% (full rule).

## 13. Deviations, incidents and CPU

**CPU, measured from the chunk metadata:**

| item | CPU-h |
|---|---|
| contrast cells (incl. the one extension) | 3.24 |
| (d) D3 power | 0.64 |
| FH family | 0.20 |
| post-hoc diagnostic | 0.02 |
| discarded pre-ruling runs | 0.06 |
| tests and development (estimated from process times) | about 0.4 |
| **total** | **about 4.6** |

That is against the 6.2 estimate and the 7.0 hard stop, which the projection never approached. Wall time
15:23-17:33Z.

**Deviations:**
1. The tie ruling arrived after launch. The runs at a91d7084f were stopped after under 2 minutes, their chunks moved
   to `r3/discarded/`, and everything was re-run at e43ed56cc (3c).
2. The lambda correction (3c'): the runs used the printed lambda. The cells stand.
3. Evidence is 2.09 MB, against the pre-spec's "under 1 MB". The per-experiment contrast records are 1.08 MB.
4. The pre-spec did not name the floor reading for classification. The report classifies on the rule without the
   floor, the conservative upper bound for every m*, and reports both readings. The choice is fixed in code committed
   before the (b) and (c) results existed (572842632).

**Incidents:**
1. Stopping the pre-ruling runs, `pgrep -f` matched my own shell and killed it. The workers were then stopped by
   explicit PIDs. There was no lane effect. This repeats a round-1 slip; I now list PIDs with ps and kill only
   explicit PIDs.
2. For about 15 minutes, four of my waiter loops (`until ...; sleep`) ran unpinned before I caught it. Their CPU use
   was negligible, but they were outside the lane rule. I stopped them and replaced them with waiters pinned first
   (`taskset -pc 90 $$`).

## 14. Reproduction

* Code:
  * contrast runs, FH family and (d): e43ed56cc (frozen export `code-e43ed56cc`);
  * diagnostic: 59b39cce5;
  * report and evidence: c6/stat-1 HEAD.
* Banks: round 2 (`r2/a2bank`; evidence STAT-C6SCI3-A2-20261209).
* Commands:

```
python -m crucible6.statval.p3_contrast run --out R3 --bank-dir R2/a2bank --cells <type/name ...> [--ext]
python -m crucible6.statval.p3_contrast dpower --out R3 --bank-dir R2/a2bank --v3-sha 0c94adfd...934df
python -m crucible6.statval.a2_fh run --out R3 --bank-dir R2/a2bank --v3-sha 0c94adfd...934df --families 1000
python -m crucible6.statval.p3_remedy run --out R3 --bank-dir R2/a2bank --cells <type/name ...>
python -c "from crucible6.statval.p3_report import report; report(R3, R2, evidence=...)"
```

* Evidence: `evidence/raw/STAT-P3-CONTRASTS-20261209/` with SHA256SUMS.
  * The contrast records are integer-coded (p-values as counts over B + 1, gains as numerators over 8 S W, signs as
    bits).
  * The export checks that the compact records reproduce every verdict at m* in {none, 0.15, 0.25}.
* Tests: `tests/test_statval_p3.py` (28 tests).
