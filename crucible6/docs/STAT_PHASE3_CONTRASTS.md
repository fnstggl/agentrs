# Phase 3 primary contrasts: size, false equivalence, power and the confirmation design (WS-STAT round 3)

Status: **PRE-SPECIFICATION**, committed before any run. DEVELOPMENT data only.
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
