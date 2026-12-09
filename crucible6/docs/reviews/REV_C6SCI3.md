# Independent re-review: C6-SCI-3 empirical size of the Family A D3 rule (WS-STAT)

Reviewer: WS-REV (independent and skeptical; did not write the verifier, the harness or the pre-specification).
Date: 2026-12-09. DEVELOPMENT data only.

Subject:
- Branch `origin/c6/stat-1`, head 3b7459679. Base feat 07375c725; the 10 commits ea5d0552d..3b7459679 are WS-STAT's.
- Pre-specification and results: `docs/STAT_C6SCI3.md` (sections 1-10 at ea5d0552d; A11 at b22a3b045; short cut at
  2b196d94a; results sections 11-13 at 3b7459679).
- Code: `src/crucible6/statval/` (bank, rule, models, evaluate, report, CLI); tests: `tests/test_statval.py`.
- Evidence: `evidence/raw/STAT-C6SCI3-20261209/`; full run tree `/workspace/crucible6-runs/stat/` (read only).
- The rule under test (WS-DX, imported; unchanged on feat since 07375c725): `discovery/disc_verifier.py`,
  `discovery/verifier.py`, `discovery/levels.py`, `evalx/l1a2.py`.

Reviewer evidence: `docs/reviews/rev_c6sci3_evidence/` (scripts, logs, `probes.json`, SHA256SUMS). Reviewer scratch:
`/workspace/crucible6-runs/rev/`. No WS-STAT or WS-DX file was edited.

## Overall recommendation: CLOSE WITH CONDITIONS (the D3 sub-item only, in a narrower scope than stated)

**What holds.**
* WS-STAT's numbers are right: I recomputed 151 of 151 classifications from the records.
* The harness reproduces `DiscVerifier.verify` exactly, the boundary is placed exactly, and the pre-registration
  held.
* No WS-STAT cell exceeds its bar.
* I ran 118 probe cells for configurations WS-STAT did not run (see the probe table below). Every one holds the 5%
  bar, except one structure:
  * probes run: least-favourable (LFC) cells at S = 3, a CAM-like E = 1 frozen control, the nuisance compare at its
    own boundary, half-banks of the critical WAIT-only cells, and stronger candidate seed heterogeneity;
  * the exception: the strongest (binding) control is the frozen control, its seeds differ strongly, and there are
    only 3 seeds.
* Outside the frozen-control probes the worst probe cell is 2.85%; with a binding frozen control whose seeds agree,
  or at S = 5, the worst is 3.35%.

For Family A v1 at W = 32, the D3 rule's per-claim size is supported:
* at S = 5 (all probes <= 3.35%);
* at S = 3 when the binding control's seeds behave alike (random, WAIT-only, the replay, or a frozen control whose
  seeds agree; all probes <= 3.30%).

**The exception (my probe FH4).**
* Setup: the frozen control is the strongest control and its seed effect is as heterogeneous as the candidate's
  (kappa 4), at S = 3. Phase 2's frozen control is the learner's own initial weights, with 3 seeds.
* Result: the least-favourable size is 4.05-4.80% at n = 6,000. Three of the five intervals straddle 5% (intake
  4.80 [4.27, 5.37]).
* Mechanism: the bootstrap resamples only 3 seeds per arm, so it sees about 2/3 of the between-seed variance.
* With S = 5 the same structure gives 2.50-3.35%.
* Under this structure the S = 3 rule runs at, not below, its declared 5%.

**Why not close as written.** The fixes below are text changes plus one scope decision, not re-runs.
1. The stated scope omits the family version and the levels protocol hash, and the programme has since moved off it.
   * D6-101 ruling 2 puts Phase 3 on Family A v2 (A2-*).
   * D6-102 (feat 6c7909e10, 09:54Z, after this review's base) adopts E1 as **"DISC_D3 v2"** for all new D3 scoring.
     In the lead's numbering, the rule WS-STAT validated (sha 4d9d1e05, code string "disc-d3/v2 (R1)") is now
     **DISC_D3 v1**, kept only to reproduce earlier outputs.
   * WS-STAT's scope line "DISC_D3 v2, sha256 4d9d1e05" therefore names, in words, the one rule it did not test. See
     the addendum below.
   * Nothing here covers Family A v2 or the adopted rule.
2. "S in {3, 5}" is supported at S = 3 only for binding controls whose seeds behave alike (above).
3. Section 12 says the rule is conservative "mainly because of the seed and world rules". WS-STAT's own records
   contradict this. Of the 2,655 subsamples in which the bootstrap component passed, the seed and world rules blocked
   7 (0.26%). Size is held by the percentile bootstrap's CI rule.
4. Two statements overstate:
   * the post-hoc n = 8,000 extension did change one secondary classification;
   * the infeasible primary cells were not "pre-specified handling" in the pre-specification's text.

C6-SCI-3 itself stays open for the tester's natural mode (N19.6) and for D1 / D2, as WS-STAT proposes.

## Verdict per item

| # | item | verdict | evidence in one line |
|---|---|---|---|
| 1 | Pre-registration integrity | CONFIRMED, with two wording PROBLEMS | Sections 1-10 are unchanged except A11 and the status line. A11 (06:52Z) and the short cut (07:19Z) precede the first evaluation chunk (07:38:03Z). A11 also precedes the first finished bank (07:16Z) and only adds cells. The frozen run code equals its commits (53/53 files). The n = 8,000 extension is primary-neutral but flipped one secondary statement. The infeasible-cell exclusion is in pre-run code, not in the pre-spec text. |
| 2 | Fidelity of the rule | CONFIRMED | I read the routing line by line against `DiscVerifier.verify`; 19/19 tests pass. My own equivalence check on 4 new configurations (ignition, mixing, catalysis, intake; S = 3 and 5; one frozen arm different from random) is exact. Each of 8 injected harness bugs is caught by at least one non-degenerate configuration. |
| 3 | Boundary construction | CONFIRMED | My own closed-form recomputation from the raw bank arrays covers all 196 feasible M1/M2 cells: max abs(excess - k m) = 8.8e-13. Monte Carlo on the real banks agrees (1M draws on the most skewed cell: 0.07440 +- 0.00006 vs 0.07444). |
| 4 | Direction of the assumptions | PROBLEM | Three hold: gating checks set to PASS is conservative (monotone); dropping the replay coupling is conservative (the coupling is positive in every bank with replay mass); sampling with replacement is the correct plug-in and conservative against WS-DX's design. Population = bank is neutral, not conservative. Frozen = random is neutral in the full-rule cells but not conservative for Phase 2's frozen control: probes F6 / FHh / FH4. |
| 5 | Model coverage | PROBLEM | WS-STAT ran LFC cells only at S = 5. Not modelled: the Phase 2 frozen control, seed x world interaction, repeated episodes, and chance behaviour that differs from random. My probes fill the first gap and part of the second: S = 3 holds except under FH4. |
| 6 | Numbers | CONFIRMED (minor omissions) | 151/151 classified cells recomputed from the records, 0 mismatches. SHA256SUMS 22/22 OK. Evidence is byte-identical to the run tree. 5 chunks re-run with WS-STAT's code reproduce the records exactly. Report tables match results.json. |
| 7 | Scope statement | PROBLEM | The family version and levels sha are missing. Since D6-102, "DISC_D3 v2" is the lead's name for the adopted E1 rule, and the validated rule is DISC_D3 v1. Phase 3 uses A v2 (D6-101). S = 3 is narrower than stated. The W >= 64 proposal leaves the validated scope. |
| 8 | Non-gating findings | CONFIRMED numerically; one PROBLEM of interpretation | Power, FWER (P5 4.75% [3.86, 5.78]; the independence formula gives 4.71%) and the vanish labelling (6/25 thermal, 6/31 ignition) are correct. The claim that the rule is conservative "mainly because of the seed and world rules" is contradicted by the records. |
| 9 | Anything else | see section 9 | The size is per claim only; checkpoint multiplicity is the binding risk for Phase 2 learning curves. The ignition WAIT-only LFC runs slightly above the effective nominal 2.5%. Section 12's single headline figures hide the dependence on where the boundary falls. |

## Evidence

### 1. Pre-registration integrity

Timeline, from git commit times and from run-tree file times and logs (UTC):

| time | event |
|---|---|
| 05:49-05:58 | `scratch/timing.py` and `plumb.py`: timing and plumbing, disclosed in the pre-spec preamble |
| 06:06:39 | ea5d0552d: the pre-specification, sections 1-10 |
| 06:22:06 | 737b31e07: the harness. The bank launched at 06:22 and was re-pinned at 06:24, frozen as code copy `code-737b31e07` |
| 06:52:21 | b22a3b045: A11 (G cells added as primary LFC cells) |
| 07:16:58 | first finished bank (intake) |
| 07:19:57 | 2b196d94a: the verdict-preserving short cut; the evaluation code frozen as `code-2b196d94a` |
| 07:38:03 | first evaluation chunk |
| 08:33:38 | 888143d46: report fixes, during the evaluation (`scratch/show.py` read partial results at 08:33) |
| 09:06-09:09 | n = 8,000 extension of four WAIT-only LFC cells |
| 09:09:29 | results.json and results.md written |
| 09:14:18 | 3b7459679: results commit |

* **Sections 1-10.** `git diff ea5d0552d 3b7459679 -- docs/STAT_C6SCI3.md` changes them only by the A11 row, the
  G-cell row and the status line. Section 7's rules, bars and scope text are unchanged.
* **A11.** It adds primary cells. Gating cells added before any evaluation can only make validation harder.
* **The short cut** is verdict-preserving by construction: reproducibility is gating, and the same stream gives the
  same compare. It is tested (`test_short_cut_preserves_the_verdict`). My re-run of an intake P6 chunk in the
  short-cut region (i 750-999) reproduces every record.
* **Frozen code.** The frozen copies used for the bank and the evaluation equal their commits. I compared 53 of 53
  files under statval, discovery, `evalx/l1a2.py` and `gen/disc` byte for byte, for both 737b31e07 and 2b196d94a.
  `--extend` already existed at 737b31e07.
* **888143d46** changed report code after partial results were visible. Both changes implement pre-specified
  quantities:
  * columns aligned across short-cut chunks;
  * Clopper-Pearson computed through beta quantiles, tested equal to the reference.
  Neither changes a decision rule. My own CP and classification code gives the same 151 classes.

**Problem 1a (wording): the n = 8,000 extension.**
* Section 7 extends only an UNRESOLVED primary cell. All four extended cells HOLD the 5% bar at n = 2,000, so the
  extension was outside the rule.
* It is primary-neutral: the four cells HOLD at n = 8,000 too.
* It did change the secondary 3.75% statement in results.json for thermal G-P1 WAIT-only: UNRESOLVED at n 2,000
  ([2.52, 4.12]), HOLDS at n 8,000 ([2.26, 2.97]). The report says "it changes no classification".
* Selection bias is not a concern. On the 6,000 fresh subsamples alone the four cells read:

| cell | first 2,000 | fresh 6,000 (i 2000-7999) | all 8,000 |
|---|---|---|---|
| thermal G-P1 WAIT-only | 3.25 [2.52, 4.12] | 2.38 [2.01, 2.80] | 2.60 [2.26, 2.97] |
| thermal L-P1 WAIT-only | 2.90 [2.21, 3.73] | 2.25 [1.89, 2.66] | 2.41 [2.09, 2.77] |
| ignition G-P1 WAIT-only | 2.80 [2.12, 3.62] | 2.33 [1.97, 2.75] | 2.45 [2.12, 2.81] |
| ignition L-P1 WAIT-only | 2.60 [1.95, 3.40] | 2.88 [2.47, 3.34] | 2.81 [2.46, 3.20] |

* So the secondary statement HOLDS on fresh data.
* "The WAIT-only test therefore runs at about its effective nominal level, not above it" is too strong for ignition
  L-P1. Its 2.81% [2.46, 3.20] is at or slightly above 2.5%, inside the 3.75% tolerance.

**Problem 1b (wording): infeasible primary cells.**
* The pre-specification says:
  * section 5: "an infeasible target (x > 1) is reported and not run";
  * section 7: VALIDATED iff every primary cell HOLDS.
* The cells actually skipped are not the x > 1 case:
  * P7 in thermal and ignition: the target is unreachable at the sitter share cap 0.5 (objective -0.104);
  * ignition P3-P6 at k = 0: the M2 candidate at x = 0 already exceeds random by 0.0003.
* `report.py` excluded INFEASIBLE cells from `missing` at 737b31e07, before any run, so the rule was fixed in code
  before the results existed. Even so, "pre-specified handling" overstates what the text says.
* The thermal and ignition verdicts should read "VALIDATED for M1 / M2; the M3 primary cell could not be
  constructed".

### 2. Fidelity of the rule

**Routing.** Read against `DiscVerifier.verify` / `policy_interventions` / `_finish`:
* **Reproducibility.** `compare(cand, {random, frozen, wait_only, contingency_shuffled_replay}, m, stream + "/repro",
  paired=(frozen, replay))`. Random has the candidate's seeds; WAIT-only has seed 0.
* **Vanish tests.** Both use the FRESH random table as chance, the knockout included. Streams are `/policy/ablation`
  and `/policy/knockout`. The intervention status ranks FAIL > INCONCLUSIVE > PASS over the lab and both parts.
* **Generalization.** The test-novel and nuisance compares run against random, frozen and WAIT-only, with
  `paired=(frozen,)` and streams `/gen` and `/gen-nuisance`. It PASSes only if both parts PASS.
* **Attribution** comes from OE and from the frozen and random tests of reproducibility.
* **Utility** is removed from gating outside intake, and for intake controller arms.
* **The verdict order** is FAIL > INCONCLUSIVE / NOT_RUN / NOT_TESTED > VERIFIED.

All identical. `full=False` (scoring.py's default) can turn REJECTED into INCONCLUSIVE, but never changes VERIFIED.

**Imported statistics.** The 80%-of-seeds rule (`ceil(0.8 S)`: 4 of 5, 3 of 3), the 50%-of-worlds rule (ties count
against the candidate), Holm, CI95 and the p-value all come from `compare` itself.

**WS-STAT's tests.** `tests/test_statval.py`: 19 passed (109 s, CPUs 28-29,84-85).

**How strong the equality test is.**
* It is real but narrow: 8 worlds, 2 seeds; a thermal controller at p 0.5 and 1.0, and an intake fused random
  candidate.
* It compares the verdict, every status, every p, CI and per-seed block, and the vanish fields. A stream, pairing or
  table-routing error would show.

**My own check (`equiv.py`).** It runs `DiscVerifier.verify` on four configurations the test does not cover and
compares `rule.assemble` on the verifier's own tables:

| configuration | verdict | assemble == verify | mutants detected (of 8) |
|---|---|---|---|
| ignition, controller p 0.6, S 3 | REJECTED | exact | 6: misses are no-ops here (frozen already equals random; controller flag outside intake) |
| mixing, fused random candidate, frozen = WAIT (differs from random), S 3 | REJECTED (intervention INCONCLUSIVE) | exact | 7: miss is the controller flag outside intake |
| catalysis, controller p 1.0, S 3 | VERIFIED | exact | 1: degenerate, every bootstrap replicate identical, so only the seed-pairing flag shows |
| intake, controller p 0.7, S 5 | VERIFIED (utility NOT_TESTED) | exact | 5 |

**Mutants.** I injected eight bugs on the statval side only:
* seed pairing dropped;
* a wrong bootstrap stream;
* `ties="exclude"`;
* the nuisance compare fed the fresh random table;
* vanish chance from one seed;
* frozen replaced by random;
* the controller flag flipped;
* the replay replaced by WAIT.

Each is detected in at least one configuration where it changes an input. The catalysis p 1.0 row shows that a
saturated configuration cannot discriminate. WS-STAT's own p 1.0 thermal case is useful only as a "VERIFIED path
exists" check.

### 3. Boundary construction

**Closed-form recomputation.** `boundary.py` recomputes, from the raw bank arrays and with my own formulas (not
`models.truths`), the population excess of every feasible M1 / M2 cell's binding quantity at WS-STAT's solved x. It
covers the tilted and half-bank weights and the test-novel cells: 196 cells, max abs(excess - k m) = 8.8e-13.
* **M1.** cand = x mean O. The replay is the sum over slot patterns of each pattern's probability times its mean.
  The probabilities are 1 - 2x + E p^2, x - E p^2, x - E p^2 and E p^2, with E p^2 = x^2 + x(1 - x)/(kappa + 1).
* **M2.** cand = x mean O + (1 - x) mean R[:, :32] (the candidate's chance pool). The replay is x times the mean
  single-slot replay plus (1 - x) mean R.
* **G cells.** The same, on OV / RV / WTV.

**Monte Carlo.** Realised subsample means, using WS-STAT's `draw` on the real banks (20,000 draws per cell):
* thermal P5: excess 0.05003 +- 0.00036;
* ignition G-P4 WAIT-only: 0.04997 +- 0.00024;
* intake P6: 0.04898 +- 0.00041 (-2.4 SE).

A vectorised 1,000,000-draw replication of intake P6 gives cand 0.07440 +- 0.00006 against the truth 0.07444. The
-2.4 SE was sampling noise in a very skewed statistic: under kappa 4 and x 0.05 the median is 0.057 and the mean
0.074.

**Monotonicity.** The solution files flag every feasible cell `monotone`.

### 4. Direction of each assumption

| assumption | claimed | my finding |
|---|---|---|
| lab, OE, utility, novelty set to PASS | upper bound | CONFIRMED. VERIFIED needs every gating check to PASS, so forcing some to PASS can only raise P(VERIFIED). The lab passed in every bank world, and the verdict and the exact verdict differ in 0 subsamples. |
| cross-world replay coupling dropped | over-states size | CONFIRMED. In a real set, world i replays world pi(i)'s actions, so cand on pi(i) and replay on i co-vary. The world bootstrap ignores that cross term, so it over-estimates the variance of cand - replay when the covariance is positive. The covariance is positive in every bank with replay mass: the replay rate rises with the number of obs_only slots replayed. Patterns 00 / 10 / 01 / 11 read 0.049 / 0.060 / 0.071 / 0.087 in thermal, 0.059 / 0.063 / 0.062 / 0.065 in ignition and 0 / 0.001 / 0.002 / 0.004 in intake; mixing and catalysis are 0. The seed-level coupling is kept: the source mask uses the same p_s. |
| worlds drawn with replacement | the plug-in for fresh i.i.d. worlds | CONFIRMED, and conservative against WS-DX's without-replacement design (finite-population factor 0.94). The NR sensitivity cell ran only for P1, whose size is 0.00% either way, so it shows nothing. |
| population = the 512-world bank | conditional on the bank (disclosed) | NEUTRAL, not conservative by construction: the plug-in truncates layout tails rarer than about 1/512. WS-STAT ran half-banks only for the full-rule P1 / P4 cells (<= 0.90%), not for the cells near the bar. My half-bank versions of the four critical WAIT-only LFC cells (HL / HG, thermal and ignition, 8 cells) read 1.80-2.90%, max upper bound 3.73%, against 2.41-2.81% on the full bank. All HOLD both bars, and the halves differ by at most 0.95 points. |
| frozen = the random table | "as disc_study does for reference arms"; no direction claimed | NEUTRAL in the full-rule cells: in the L-random cells, the joint random-and-frozen LFC pass equals the random pass to within 0.05 points (e.g. ignition L-P1: 0.70% vs 0.75%). NOT CONSERVATIVE for Phase 2: `scoring.learner_arm` makes the frozen control the learner's own initial weights. That arm has its own seeds, runs with E = 1 for CAM (an `ObjectArm`), may have seed effects, and may sit above random, in which case it binds and is seed-paired. My probes: F6 (CAM-like E = 1 frozen at the random boundary) 0.95-1.35%; FHh (frozen above random, binding, seeds alike) 2.45-3.30%; FH4 (frozen binding with kappa 4 seed heterogeneity, S = 3) 4.05-4.80% at n 6,000, with intake, ignition and catalysis intervals reaching 5.37 / 5.20 / 5.00%; FH5 (the same at S = 5) 2.50-3.35%. |

### 5. Do M1 / M2 cover what Phase 2 and Phase 3 learners produce?

**What is covered.**
* controller-like masked competence (M1);
* learner-like per-episode competence with a random-policy chance part (M2);
* seed heterogeneity kappa 4;
* S = 3 and 5;
* candidate E = 1 and 4, including a CAM-like E = 1 candidate against E = 4 controls;
* a chance-decile tilt;
* half-banks.

The Phase 2 diagnosis (D6-101: recurrent PPO is near-random, entropy 0.98-0.99 of uniform) is close to the k = 0
cells, which never pass (<= 0.05%).

**What is missing**, roughly in order of risk:
1. **The frozen control as Phase 2 builds it**: initial weights, its own seeds, E = 1 for CAM, possibly binding.
   * It is not in WS-STAT's grid.
   * My probes (section 4) show this is the one structure that moves the size to the bar at S = 3.
   * Mechanism: `hierarchical_replicates` resamples each arm's S seeds with replacement. At S = 3 that gives 10
     distinct seed multisets and about (S - 1)/S = 2/3 of the between-seed variance. When the binding control has
     its own between-seed spread, the CI rule loses its margin.
   * In FH4 the frozen arm's between-seed standard deviation is about 0.07-0.09, 1.4-1.9 margins. That is a
     stress value; Phase 2's real frozen spread is unmeasured.
2. **Least-favourable cells at S = 3.** Section 7's LFC cells (A4: the quantity that governs an intersection-union
   test) were run only for P1 and P4, both at S = 5. At S = 3 only the binding random control has an LFC reading,
   from the full-rule P5 / P6 records (1.20-1.80%). My L5 / L6 / G5 / G6 cells (40 cells) read 0.40-2.20% and all
   HOLD both bars.
3. **Where the boundary falls.** The P cells' low full-rule size comes partly from the boundary sitting at small x
   (about 0.05-0.07), where Beta(x kappa, (1 - x) kappa) is very skewed: most subsamples sit below the margin.
   * Stronger candidate heterogeneity at the same x lowers the size further (K1 / K2, kappa 1 / 2: 0.30-1.20%).
   * A boundary at larger x raises it. With the frozen arm above random and its seeds alike, x_c is about 0.10-0.12
     and the size is 2.45-3.30% (FHh).
   * A learner whose competent episodes trigger less often than obs_only's 0.82-0.99 needs a larger x, so it sits in
     that higher regime. Not modelled.
4. **The nuisance compare at its own boundary**, WS-STAT's "not validated" item 3. This is the configuration the
   nuisance check exists for: a candidate that works on fresh and test-novel worlds but has memorised species
   identities. My N cells (P1, P4, P5; vs random and vs WAIT-only; 30 cells) read 0.00-2.85% and all HOLD both bars.
5. **Seed x world interaction and repeated episodes.** In M2, competence is i.i.d. per agent-episode given p_s, and
   the competent outcome is obs_only's fixed per-world outcome. A real seed may be competent only in some layouts,
   and a near-deterministic policy repeats itself across its E episodes; P6 (E = 1) is the extreme of the latter.
   Not probed.
6. **Chance behaviour other than the random policy's.** Examples: a learner that idles near heat sources in some
   layouts, or whose competence concentrates in chance-rich layouts. The tilt cells reweight layouts but do not
   correlate competence with chance. Not probed.
7. **Two agents of one episode** are independent competence draws; real agents share a policy. Minor.

### 6. Numbers

* `sha256sum -c SHA256SUMS`: 22 / 22 OK. The evidence banks and results.json are byte-identical to the run tree.
* `recompute.py`: every cell's k and n from the int8 records equals results.json. My Clopper-Pearson bounds equal
  results.json's to 1e-9, and my classification at the pre-specified bars equals results.json's in 151 / 151 cells.
  Overall VALIDATED, and VALIDATED per type; the infeasible cells are thermal P7, ignition P3-P6 at k 0, and ignition
  P7.
* `determinism.py` re-ran five chunks with WS-STAT's code on the committed banks: a full-components chunk, a short-cut
  chunk, two extension chunks and a G chunk. Every verdict, status, LFC and bootstrap-only column equals the
  committed records, and every solved x equals the committed solution.
* Report text against results.json, all matching:
  * the 11.2 table (30 / 30 entries);
  * null maximum 0.05% (upper bound 0.28%);
  * bootstrap-only at most 1.8% (intake and ignition P5);
  * stress <= 0.65%;
  * half-banks <= 0.90% (largest gap 0.6 points, catalysis P4);
  * NR 0.00%;
  * the LFC table, the power ranges, the FWER and the vanish counts.
* **Omissions.**
  * The power table leaves out P2 (k = 2: 2.6-5.4%). P2 supports the text's conclusion.
  * The ignition row of the "worst LFC cell" table names the worst cell at n 8,000 (L-P1). At n 2,000 the worst was
    G-P1 (2.80%).
  * The binding control is random in every primary cell, as stated. In three stress / bank cells it is not: ignition
    T-up P1 / P4 (WAIT-only), ignition H1 P4 and thermal T-down P4 (replay). Only the first is mentioned.
  * The "Run" paragraph names the evaluation code (2b196d94a) but not the report code that produced results.json
    (it includes the 888143d46 changes).

### 7. Scope statement

* Section 12's scope line is "DISC_D3 v2, sha256 4d9d1e05; W = 32; S in {3, 5}; E in {1, 4}; candidate structures
  M1 and M2". It does not name:
  * **the family version.** The run is Family A v1 (`A-<type>`, `disc_config("v1")`, val / test-novel block
    50000-50511), the version scoring.py uses for Phase 2 (W = 32 by default, HeldOut start 6000);
  * **the levels protocol.** `LV.protocol_sha256()` = e50c1d5f...053af carries alpha, the bootstrap size and both
    heuristic rules. The harness asserts it (`check_declarations`), but the scope line should name it.
* **"DISC_D3 v2" now names a different rule.** It is the validated rule's code version string `disc-d3/v2 (R1,
  2026-12-08)`. D6-94 identifies that rule only by its sha. D6-102 (merged after this review's base; see the
  addendum) calls it DISC_D3 v1 and gives "DISC_D3 v2" to E1 heat attribution, adopted for all new scoring. "v2" is
  also Family A v2 (A2-*, D6-99 / D6-100). Cite the shas.
* **The programme has moved on since the base.** D6-101 ruling 2 puts the confirmatory Phase 3 on Family A v2 for
  every type, and assigns E1 (a heat-type firing counts only if the agent heated that cell) as a versioned DISC_D3
  change. Family A v2 is listed as not validated (item 5), but the closure proposal does not say that the
  confirmatory programme falls outside the scope.
* **"S in {3, 5}, E in {1, 4}".** It is backed by LFC cells only at S = 5. At S = 3 it holds for binding controls
  whose seeds behave alike and is at the 5% bar under FH4 (sections 4-5). E = 1 applies to the candidate only; the
  controls always have E = 4.
* **The W >= 64 power proposal** leaves the validated scope (W = 32 only; item 6 of "not validated"). If it is
  adopted, the size must be re-measured at W = 64. The bank supports that.
* **Nothing else is claimed beyond the scope.** The "not validated" list is accurate: the vanish test's own size,
  D1 / D2, the nuisance boundary, the tester's natural mode, A v2 and the other families, other W, multiplicity.

### 8. Non-gating findings

* **Power** (k = 2 and 4; 500 subsamples each), recomputed:

  | cell | k = 2 | k = 4 |
  |---|---|---|
  | P1 | 1.2-12.6 | 78.6-100 |
  | P2 | 2.6-5.4 | - |
  | P3 | 31.2-98.4 | 100 |
  | P4 | 6.8-10.8 | 57.6-63.0 |
  | P5 | 5.8-8.2 | - |
  | P6 | 2.0-4.4 | - |

  INCONCLUSIVE is 0 in every power cell. Fairly reported, except that P2 is omitted.
* **FWER across types at the joint boundary**, recomputed per subsample index:
  * P2 2.00, P4 1.80, P5 4.75 [3.86, 5.78], P6 1.85;
  * the independence formula 1 - prod(1 - p_t) gives 2.03 / 1.79 / 4.71 / 1.89, consistent with independent banks.

  Fairly reported. The P5 upper bound is above 5%.
* **Vanish-test labelling**, P6 at k 2: reproducibility PASS in 25 (thermal) / 31 (ignition) subsamples; among
  them, ablation FAIL 6 / 6, INCONCLUSIVE 0, knockout FAIL 0. Correct. The proposal (FAIL only when CI95
  lo(intervened - random) > margin) leaves the PASS region, and therefore every VERIFIED, unchanged, as claimed.
* **Interpretation problem.** Section 12 says: "The rule is conservative, mainly because of the seed and world rules
  and the conjunction with generalization."
  * WS-STAT's records contradict the first half: over 125 cells (every L and G cell, and the binding control of
    every full-rule k = 1 cell), the seed and world rules blocked 7 of 2,655 bootstrap passes (0.26%; largest gap
    0.1 points). In my 118 probe cells they blocked 25 of 4,559.
  * The heuristic rules add almost nothing at the boundary. The CI rule does the work: CI95 lo > margin, a one-sided
    2.5% percentile test.
  * The full-rule rate sits below the LFC rate because of the conjunction: the generalization compare is near its
    own boundary, the vanish test is noisy (ablation PASS at k = 1 is 36% in thermal P5 and 9-13% in P6), and frozen
    duplicates random.
  * This matters for future rulings. On this evidence, relaxing the seed or world rule would not raise the size;
    relaxing the CI rule to the declared 5% would.

### 9. Anything else

* **Per-claim size only.** scoring.py verifies every type at every checkpoint.
  * With S = 3 the across-type FWER at one checkpoint is already 4.75% [3.86, 5.78], and a learning curve repeats it
    K times.
  * No learner-level statement ("discovered at least one Family A mechanism") may rest on this validation until the
    lead rules on WS-STAT's multiplicity proposal (pre-spec section 9). Nor may a Kaplan-Meier time-to-first-discovery.
* **The headline figures depend on the model.** "0-1.4% for the full rule" and "each component at or below about
  2.8%" are true of the modelled configurations. They mostly reflect the boundary sitting at small x, and controls
  whose seeds behave alike. The size that the rule guarantees at S = 3 is closer to the declared 5% than to these
  figures (section 5.3; FH4).
* **The vanish test's own size is unvalidated** (P7 is infeasible).
  * On v1 worlds no passive policy in the bank beats random: sitter 0.058 / 0.062 against random 0.085 / 0.080.
    So a purely passive candidate cannot pass reproducibility either.
  * A mixed active-and-passive candidate is not covered.
* **The WAIT-only control is the tightest homogeneous component.**
  * 2.41-2.81% at n 8,000 in thermal and ignition; 1.80-2.90% on the half-banks.
  * It has a single seed, and its mass sits in about 10% of the layouts.
  * It is the cell to re-check first under Family A v2 or E1.
* **Operational notes (this review).**
  * The wrapper shell of my first background probe run was unpinned for about 20 s while idle in `wait`; it sat on
    CPU 4. I pinned it with `taskset -p` as soon as I saw it.
  * Several short read-only commands early in the review (git log / show / diff, grep, sed, cat) ran in the
    harness shell before I began pinning every shell with `taskset -pc 28-29,84-85 $$`.
  * Every python process ran pinned to 28-29,84-85.

## Reviewer probe cells

These are not WS-STAT's pre-registered grid. DEVELOPMENT data, conditional on the committed banks.

**How they were run.** Each cell uses WS-STAT's banks and its `models.draw` / `rule.assemble` / `compare` code,
unchanged, at n = 2,000 subsamples unless noted. Labels are `crucible6/statval-rev/v1/<type>/<cell>/<i>`, disjoint
from WS-STAT's. Bars as in section 7: 5% primary, 3.75% secondary. The quantity is the LFC pass of the named control
(p < alpha, CI95 lo > margin, seed rule, world rule). The full table is `rev_c6sci3_evidence/probes.json`.

| cell family | what it tests | cells | rate range (%) | max CP upper (%) | 5% bar | 3.75% bar |
|---|---|---|---|---|---|---|
| L5 / L6 | reproducibility LFC of WAIT-only and of the replay at S = 3 (P5: E 4; P6: E 1) | 20 | 0.50-2.15 | 2.88 | HOLDS | HOLDS |
| G5 / G6 | test-novel compare LFC vs random and vs WAIT-only at S = 3 | 20 | 0.40-2.20 | 2.94 | HOLDS | HOLDS |
| N-P1 / P4 / P5 | nuisance compare at its own boundary vs random and vs WAIT-only (WS-STAT's "not validated" item 3) | 30 | 0.00-2.85 | 3.68 | HOLDS | HOLDS |
| HL / HG | the four critical WAIT-only LFC cells (P1; thermal, ignition) on each half-bank | 8 | 1.80-2.90 | 3.73 | HOLDS | HOLDS |
| F6 | P6 at the random boundary with a CAM-like frozen control (E = 1, as `scoring.learner_arm` builds it), frozen at its own boundary, seed-paired | 5 | 0.95-1.35 | 1.96 | HOLDS | HOLDS |
| K1 / K2 | stronger candidate seed heterogeneity (kappa 1, 2; S 3, E 4) vs random | 10 | 0.30-1.20 | 1.78 | HOLDS | HOLDS |
| FHh | frozen above random and binding (x_f 0.05), seeds alike; candidate kappa 4, S 3 | 5 | 2.45-3.30 | 4.18 | HOLDS | 3 UNRESOLVED |
| FH5 | binding frozen with kappa 4 seed heterogeneity, S = 5 | 5 | 2.50-3.35 | 4.24 | HOLDS | 3 UNRESOLVED |
| FH1 | binding heterogeneous frozen, S = 3, E = 1 (CAM-like) | 5 | 2.50-3.60 | 4.51 | HOLDS | 3 UNRESOLVED |
| FH4 (n 6,000: part 2 i 0-1999 + part 4 i 2000-5999) | binding heterogeneous frozen, S = 3, E = 4 | 5 | 4.05-4.80 | 5.37 | 2 HOLD, 3 UNRESOLVED (intake 4.80 [4.27, 5.37], ignition 4.63 [4.12, 5.20], catalysis 4.45 [3.94, 5.00]) | 1 UNRESOLVED, 4 VIOLATED |

**FH construction.** The frozen arm is an independent M2 draw on the same worlds, at x_f = 0.05 and kappa 4 (its own
three seeds). The candidate is M2 at x_c = x_f + m / (mean O - mean R[:, :32]), so delta_frozen = m exactly and the
frozen arm is the strongest control (random's delta is m + x_f (mean O - mean R) > m).

## Required fixes (before the lead closes the D3 sub-item)

1. **Scope line** (section 12 and the status file). State it as: "Family A v1 (A-<type>, gen.disc v1, W = 32),
   DISC_D3 sha256 4d9d1e05...21a92c8, levels protocol sha256 e50c1d5f...053af; per-claim size; candidate structures
   M1 / M2; S = 5, or S = 3 when the binding control's seeds behave alike (random, WAIT-only, replay, or a frozen arm
   whose seeds agree); candidate E in {1, 4} against E = 4 controls."
   * Add: "Not Family A v2 (A2-*, the Phase 3 family per D6-101), and not DISC_D3 v2 (E1 heat attribution, adopted
     by D6-102 for all new D3 scoring). Any change to either reopens the size question."
   * Name the validated rule "DISC_D3 v1 (D6-94; D6-102 numbering)" with its sha. Never call it "v2".
2. **Section 12's explanation.** The seed and world rules almost never bind at the boundary (7 of 2,655 bootstrap
   passes blocked); size rests on the CI rule. Say so, and give the full-rule and LFC figures as model-dependent
   (section 5.3 of this review).
3. **Extension wording (11.2).** Replace "it changes no classification" with: "It changes no primary classification.
   It changed the secondary 3.75% statement of thermal G-P1 WAIT-only from UNRESOLVED to HOLDS, which also HOLDS on
   the 6,000 fresh subsamples alone (2.38% [2.01, 2.80])." Replace "not above it" with "at or slightly above the
   effective nominal 2.5% (ignition 2.81% [2.46, 3.20]) and inside the 3.75% tolerance".
4. **Infeasible cells (11.2).** Do not call it "pre-specified handling". Say the exclusion was fixed in report.py at
   737b31e07, before any run. Qualify thermal and ignition as "VALIDATED for M1 / M2; M3 not constructible on natural
   banks".
5. **The frozen control and S = 3.** State that frozen = random is a modelling assumption, and that Phase 2's frozen
   control (initial weights; E = 1 for CAM) is covered only by the reviewer's probes. Either:
   * adopt the probes as a documented post-hoc supplement and narrow S = 3 as in fix 1; or
   * pre-register and run a frozen-heterogeneity cell (FH-type, S = 3 and 5) in WS-STAT's own harness.

## Conditions on the closure (lead)

1. **S = 3 natural-condition claims.**
   * The frozen arm's per-seed caused rates are reported with every D3 verdict.
   * If frozen is the strongest control and its seeds differ by a margin or more, the verdict is not used as
     evidence unless S >= 5.
   * Simpler: adopt WS-STAT's own power proposal of S >= 5 for natural-condition experiments. At S = 5 every probe
     holds, with the worst at 3.35%.
2. **Per-claim only.** No learner-level or time-to-first-discovery claim until the multiplicity rule is ruled on.
3. **W >= 64.** If the power proposal is adopted, size needs to be re-measured at W = 64 first.
4. **Phase 3.** Family A v2, and E1 if adopted, need their own size validation before a natural-condition claim.
   Validate the WAIT-only, vanish-test and frozen-heterogeneity cells first.

## Nice to have

* Power table: add P2. Name the report code commit in the "Run" paragraph. Name all non-random binding controls in
  the stress / bank cells.
* Run an NR sensitivity cell on a configuration whose size is not 0 (P4 or P5).
* Equality test: add an S = 3 configuration, a fused candidate whose frozen arm differs from random on a heat type,
  and an ObjectArm path. Keep the mutation check (`equiv.py`) as a test.
* Before a confirmatory registration, add model cells for the structures in sections 5.3 and 5.5-5.6: weaker
  competent outcomes (a boundary at larger x), seed x world interaction, repeated episodes, chance behaviour other
  than random's, and competence concentrated in chance-rich layouts.

## Addendum: D6-102 (merged on feat at 09:54Z, after this review's base and after WS-STAT's results)

I read feat after pushing this review. 6c7909e10 (D6-102) changes how this closure has to be read.

* **Renaming.** "DISC_D3 v2" is now E1 heat attribution (`disc_verifier.DISC_D3_V2`): a thermal or ignition firing
  counts for an agent only at a cell that agent APPLY_HEATed within 16 ticks.
* **Adoption.** D6-102 ruling 1: v2 is "the D3 version for all new D3 scoring, including every Phase 3 claim". The
  declaration WS-STAT validated (sha 4d9d1e05) "stays available only to reproduce earlier outputs".
* **Defaults.** `DiscVerifier` still defaults to that declaration (`dproto=None`), and `statval.check_declarations`
  still passes on feat. A harness run on feat would therefore validate v1 unless it is told otherwise.

Consequences:
1. **Scope.** The validated rule is DISC_D3 v1 (D6-94), the legacy rule. WS-STAT's scope line ("DISC_D3 v2, sha256
   4d9d1e05") now reads as the adopted rule. Required fix 1 is no longer cosmetic: the line must say v1.
2. **Heat types under v2.** The heat-type chance structure changes: WAIT-only falls to 0 and random to 0.020 / 0.016
   on A v1 (protocol 8.9). The tightest component validated here, the WAIT-only LFC at 2.4-2.8% in thermal and
   ignition, does not exist under v2. The new chance regime resembles intake's (random 0.024), where every cell here
   holds. That is a reason to expect v2 to hold, but it is not a validation.
3. **Non-heat types.** By its declaration, v2 changes nothing for intake, mixing and catalysis ("other types keep the
   v1 rule"). If the code path is unchanged for them, WS-STAT's results for those three types on A v1 carry over to
   v2. The diff touches `attributed_detector`, `record_aux` and `ControllerArm.table`, so this needs a test asserting
   equal v1 / v2 tables on non-heat types. I did not check it.
4. **What the closure now covers.** Closing C6-SCI-3's D3 sub-item in this scope closes it for a rule the programme
   no longer uses for new claims. Before any natural-condition claim under DISC_D3 v2, the size validation must be
   re-run for v2:
   * thermal and ignition on A v1 (the bank's heat-type arms re-extracted with v2 attribution);
   * all five types on A v2.
   WS-STAT's harness can do this. It needs a `dproto` argument and a new pre-specification.

My recommendation stands as CLOSE WITH CONDITIONS for DISC_D3 v1 on Family A v1, with one added condition (5 below).

5. No natural-condition claim under DISC_D3 v2 (E1) rests on this validation. The v2 re-validation must come first:
   heat types on A v1, all types on A v2.

## Reproduction

Run from `crucible6/` with `PYTHONPATH=src`, `CUDA_VISIBLE_DEVICES=""`, `JAX_PLATFORMS=cpu` and `OMP_NUM_THREADS=1`,
under `taskset -c 28-29,84-85`. Paths: EV = `evidence/raw/STAT-C6SCI3-20261209`, D =
`docs/reviews/rev_c6sci3_evidence`; OUT is any scratch directory.

```
python -m pytest -q -p no:cacheprovider -n 4 tests/test_statval.py      # 19 passed
python -I D/recompute.py EV; python -I D/recompute2.py EV; python -I D/rules_effect.py EV
python -I D/ext_check.py EV; python -I D/bankcheck.py EV; python -I D/doccheck.py docs/STAT_C6SCI3.md EV/results.json
python -I D/boundary.py EV src; python -I D/mc_big.py EV src; python -I D/mc_intake.py EV
python -I D/determinism.py EV src OUT/repro
python -I D/equiv.py src
python -I D/supp.py  EV src OUT/supp  i/4 2000      # i = 0..3: L5/L6/G5/G6/F6
python -I D/supp2.py EV src OUT/supp2 i/2 2000      # i = 0..1: half-bank WAIT, FH1/FH4
python -I D/supp3.py EV src OUT/supp3 i/4 2000      # i = 0..3: nuisance boundary
python -I D/supp4.py EV src OUT/supp4 i/4           # i = 0..3: FH4 extension, FHh, FH5, K1/K2
python -I D/summarise.py OUT D/probes.json
```

Compute: about 1.7 CPU-h on CPUs 28-29 and 84-85 (probe cells 1.42 CPU-h, plus tests, the equivalence check and the
re-runs). Disk: under 2 MB in `/workspace/crucible6-runs/rev`.
