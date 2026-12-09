# ADV-MATH on VCEN — Round 4 adversarial review (guarantees, proofs, scope of invariants)

Reviewer ADV-MATH (session 2, 2026-12-08; CPU 49, 1 thread). I authored no design and no Round-1 proposal. Design under
review: `reviews/R3/SYN-VCEN/DESIGN.md` (+ `PREDICTIONS_FROZEN.md`, `checks/`). Lens: every guarantee restated, hidden
assumptions listed, counterexamples where a statement overreaches, consistency with `theory/ROUTING_IMPOSSIBILITY.md`
(RI), `theory/FORGETTING_TAXONOMY.md` (TX), `theory/RETENTION_GUARANTEES.md` (RG), `reviews/R2/THEORY-R2.md`.
Executable checks: `reviews/R4/checks/ADV-MATH_on_VCEN_checks.{py,out,json}` (C1-C9; ≈ 15 s on one thread, seeded,
deterministic) [EMP-ours, single reviewer, not yet independently rerun]. Tags as in README rule 5.

---------------------------------------------------------------------------------------------------------------------

## 1. Faithful restatement

VCEN keeps persistent knowledge as **versioned local mechanisms**: per output slot, a library of Normal–Inverse-Gamma
(NIG) linear models over an append-only, content-hashed feature registry. A six-step operator assigns each event to
reliability / rank growth / recurrence / new version / feature expansion / revision; a version is spawned only if a
**routability rule** holds ("do not version what you cannot route", labelled [THM-ours, corollary of RI Cor R1.2/R1.3]).
Queries are routed per sample by a closed-form posterior over versions from conjugate cue models, declared history
blocks and a prior that is either the stream filter ("stream mode") or usage counts ("independent mode"), chosen per
family in the manifest. Rungs V0 → V6 add substrate (V0+), versions (V1), learned routing (V2), admission with backfill
(V3), protected residuals (V4), consolidation (V5), renewable capacity (V6).

Claimed guarantees (DESIGN §2.1): G0.1 objective-level equality to joint ridge (tol); G0+.1 bitwise in canonical mode
"on any IEEE-754 binary64 platform"; G0+.2 prior selection a function of statistics; G0+.3 evidence maximisation
recovers min-norm LS on E-B1; G1.1 per-version exactness given an order-dependent partition; G1.2 evidence integrity;
G1.3 sealed snapshot bitwise for every x (family A, whole space); G1.4 recoverability within β = 0 (family E); G1.5
Bayesian false-spawn bound only; G1.6 routing lower bounds respected, TV = 0 ⇒ posterior = prior; G2.2 protected-routing
region; G2.3 margin certificate ("bitwise unchanged iff every new log-score ≥ 36.7 nats below max"); G3.1-G3.3
certified-zero admission (bitwise on the HistoryEnvelope box); G3.4 impossibility; G4.1 finite-set projection.
"Never claimed": per-task fresh-sample retention, correct routing or allocation, causal identification, zero forgetting.
The design stakes itself on ≈ 75 frozen predictions (§5), five whole-design falsifiers F1-F5 (§5.14) and seven
"not worth it" predictions NW1-NW7.

## 2. Pre-registration audit

| item | finding |
|---|---|
| hash | `sha256(PREDICTIONS_FROZEN.md)` = `99eeaa6b103b56f550c09119590afa8506cf48dd38f72e93589f946c5046c2d2` — **matches** `PROGRESS.md` and STATUS (recomputed 23:36 UTC) |
| §5 now vs frozen copy | DESIGN.md §5 equals `PREDICTIONS_FROZEN.md` byte for byte except a trailing separator line: **no prediction changed after the checks** |
| order of events | Not provable from git (one commit, 63ce9cd1f, holds design, freeze and checks). The session-2 agent transcript (ephemeral, outside the repo) shows: §5 appended 23:03:13 with the hash printed, frozen copy written 23:03:22, `checks/check1_assignment.py` first written 23:05:14, `check1b` 23:06:16. The freeze preceded the checks [CODE transcript timestamps, read-only] |
| independence of the freeze | weak by construction: same agent, hash stored in its own PROGRESS.md, no commit between freeze and data. Acceptable for a design round; Round 5 should commit the frozen file before any run |
| post-hoc amendments | A1 (BOCPD "new" mandatory), A2 (drift alternative removed from V1-V5), A3 (reliability alternative demoted to an ablation) — all disclosed in §1.3 and §9. Consequence not stated: §5 is unchanged but now tests a **different operator** than the one it was written for (e.g. the §2.2 row "noise-scale jump → duplicate; drift → chain: targeted" now rests on no dedicated hypothesis in V1) |
| decision rule | asymmetric and lenient: an absolute claim is "supported" with a lower bound of θ − 0.02; a comparative claim needs only lower bound > 0 (not > δ). Everything between is "inconclusive", which with 5 seeds is a wide band (half-width 1.24 × seed sd) |

**Predictions that are weak or practically unfalsifiable.**
- **NW1-NW7 one-sided "≤ +δ" claims** (P4.5, P6.6, P9.6, P8.6, P7.5 …) are refuted only if the lower 95% bound exceeds
  δ. Under the frozen rule with 5 seeds (check C8, 50,000 simulated experiments per cell): a rung with a true gain of
  **+0.08** (2.7 × the 0.03 threshold) escapes refutation in **44%** of experiments at a seed sd of 0.04; a true gain of
  +0.05 escapes in 60% (sd 0.02) and 86% (sd 0.04). Seed sds of 0.02-0.10 are typical in the bench calibration
  (`results/bench_calibration/CALIBRATION.md`, n = 3 half-widths). The "not worth it" verdicts are therefore biased
  toward confirmation. Fix: state them as equivalence claims (supported only if the upper bound < δ) or pre-register
  the power.
- **P1.3** ("exactly 1 version per slot in every seed") is refuted only by the *conjunction* "≥ 2 versions **and** a loss
  > 0.01": spurious spawns without loss cannot refute the version-count claim. P2.2/P4.3 are cleanly refutable.
- **P5.4** (no schema-free history-routing gain) and **P6.3** (≤ 0.10 on other regimes) predict failures that are
  forced by RI Thm R1; they are controls, not evidence for VCEN.
- **F2** is the design's most honest falsifier; it requires the B-RP-L fairness arm (Q-SYNVCEN-3), which does not exist
  yet. Without it F2 cannot fire.

## 3. Objections, each with a counterexample

### O1. The routability rule is not a theorem and does not do what it claims  [THM-ours + EMP-ours, C2, C3, C6]

Restated: a new version u is admitted iff (R-a) D_B(C_u, nearest cue model) ≥ log(1/ε_r), ε_r = 0.2, "so a single query
is misrouted with probability ≤ e^{−D_B} ≤ ε_r (RI Thm Q3(b))", or (R-b) 1/ĥ ≥ 10 log(1/ε)/D̂_B^pred.

Hidden assumptions and counterexamples:
1. **Equal priors.** RI Q3(b)'s one-sided bound BC^W is for the likelihood-ratio rule with equal priors. With priors
   (π_u, π_v) the one-sided error of the MAP rule is only ≤ √(π_u/π_v)·BC. In independent mode the prior is the usage
   Dirichlet, and a freshly spawned version has tiny usage. Exact Gaussian computation at D_B = log 5 exactly (C2a):
   misrouting of the new version's own queries is 0.036 at π_v = 0.5, **0.30 at π_v = 0.01 and 0.55 at π_v = 0.001**;
   its mean mixture weight on its own queries is 0.68 and 0.45. The stated bound (0.2) fails for π_v ≲ 0.03.
2. **Gaussian cue model of a non-Gaussian cue law.** C_v is a Normal–Inverse-Wishart model. Cue law u = 0.9·N(0, 0.05²)
   + 0.1·N(10, 0.05²), v = N(0, 0.05²) (C2b): the plug-in Gaussian D_B is **1.73 ≥ log 5 (certified routable)**, the true
   D_B is 0.053, and the fitted router sends **89.7%** of u's queries to v. Multimodal cues are not exotic: the design
   itself names E-B5 `missing`'s [κ·m, m] mixture as a misspecified cue (§4.3).
3. **Window estimation in schema-free mode.** The new version's cue model is estimated from the pending window. With
   IDENTICAL cue laws N(0, I) and the existing model fitted on 2,000 samples (C2c): the plug-in D_B certifies
   routability in **80% of draws at d_c = 21, n_window = 32** and **72% at d_c = 32, n_window = 64** (0% for d_c ≤ 8).
   Schema-free cue blocks are "all of x" (§1.2), e.g. d_c = 21 on E-B4. The rule therefore admits exactly the
   unroutable versions it exists to block whenever d_c ≳ n_window/2.
4. **(R-b) is vacuous or wrongly scaled** (C3). For equal-variance Gaussian predictives, passing the spawn test
   (BF ≥ e^τ over W_p·b samples) implies D_B ≥ τ/(4W_p b) in expectation, i.e. 0.625/b, while (R-b) with the segment
   length in samples (b/ĥ) needs only 0.251/b: **(R-b) is implied by the spawn test at every batch size**. If instead
   1/ĥ = 64 is read in events (the unit in which h = 1/64 is defined) against a per-sample D_B, (R-b) demands a per-sample
   mean shift ≥ 1.42 σ, which rejects real regime changes at b ≥ 4 (the spawn test alone accepts 1.12 σ at b = 4,
   0.56 σ at b = 16). The units are not stated; either reading defeats the rule's purpose. Moreover (R-b) is
   mode-blind: an (R-b)-only version is "stream-routable", yet in independent mode (E-B4, E-B5, E-B9) no stream prior
   exists, so such a version is unroutable by the design's own definition and is admitted anyway.
5. **"An unroutable version only fragments evidence" is false as a statement about knowledge.** RI Cor R1.2/R1.3 bound
   the end-to-end excess of *any* rule when the history is uninformative now; they say nothing about later histories.
   Pooling conflicting evidence into one sufficient statistic is irreversible without raw rows (V1/V2 have none beyond
   W_p events). C6: regimes y = ±2x with identical cue laws in phase 1 are pooled (w = 0.10); when a distinguishing
   cue appears in phase 2, the pooled learner's MSE is **3.98 (= the target variance)**, a learner that had versioned the
   two regimes by stream history routes immediately (**MSE 0.019**). Under TX §2.8 the rule *creates* irreversible
   destruction events; it trades family-E recoverability for fewer versions. That is a defensible engineering choice,
   not a corollary of RI.

Required change: (i) relabel C-SYNVCEN-4 as [HYP] design rule; (ii) use the prior-corrected bound √(π_u/π_v)·e^{−D_B}
with the mode's actual prior; (iii) compute D_B with a held-out / cross-fitted estimate and a finite-sample margin
(or a two-sample test), never the plug-in from the triggering window; (iv) state units and make (R-b) apply only in
stream mode; (v) when the rule blocks a spawn, keep the window's raw rows (or a version-tagged reservoir) so the
regime can be split later — otherwise report each blocked spawn as a potential TX 2.8 event.

### O2. "TV = 0 ⇒ posterior = prior" holds for the true laws, not for estimated cue models  [EMP-ours, C4]

G1.6 and the §2.2 row for C-R2ROUTE-5 claim survival "by construction". With two versions whose true cue laws are
identical, NIW cue models (prior centred on the truth, which favours VCEN) fitted on n samples each, equal priors:
at d_c = 21, n = 200, the mean |p − ½| is 0.26 and **22% of fresh queries get posterior ≥ 0.9 on an arbitrary
version** (67% at n = 50; 0.8% at n = 1,000; at d_c = 4, n = 200: 0.09%). The excess squared risk over the Bayes
(prior-mixture) predictor is E(p − ½)²·‖μ_u − μ_v‖² = 0.087·gap² at d_c = 21, n = 200. This is the X3 failure mode of
C-R2ROUTE-5 in reduced form; it vanishes only as n/d_c → ∞. The row should read "partially; asymptotic". A cheap fix
is VMWM's agreement-region idea or a cross-fitted test of cue-law equality before cue evidence is used.

### O3. G2.3 margin certificate: wrong constant, false "only if", order dependence  [EMP-ours, C1]

RG Thm 4(c) gives "gap ≲ −36.7"; G2.3 turns it into an "iff". In float64 (C1):
- appended LAST with normaliser in [1, 2): gaps 36.70 and 36.73 **change** the old weights' bits; 36.74 does not. The
  threshold is 53·ln 2 = 36.737, not 36.7;
- "only if" is false: with normaliser ≈ 3 (two near-tied leaders) a gap of 36.2 leaves all bits unchanged;
- the new version is summed in whatever position the implementation puts it. With random summation positions
  (sequential and numpy), bits change in **21% of cases at a 37-nat gap and 0.9% at 40 nats**; with an exactly rounded
  normaliser (`math.fsum`, i.e. canonical mode) in **38% / 2.3% / 0.4% / 0.37% at 37 / 40 / 45 / 50 nats** (round-half-even
  ties). **No finite gap certifies bitwise invariance unless the new term is added last to a sequential float sum**.
Correct certificate: exact zeros (top-k truncation, which VCEN already has) or "summed last and gap > 53 ln 2". The
"certified fraction" reported under G2.3 must use one of these.

### O4. Sealed snapshots are checkpoints off the inference path; β = 0 recoverability needs an oracle  [THM-ours]

G1.3 is correct as an integrity statement (RG Thm 1 under A-DET and a verified closure): x ↦ W_sᵀz(x) is bitwise fixed
for every x. But the default predictor (§1.3a) uses the *active* W_v, not W_s; only V2's opt-in protected-routing mode
serves snapshots. So G1.3 guarantees a stored object, and §5.15's "L1: sealed snapshots (G1.3, region = whole space)"
should not be read as retention. G1.4 ("recoverable within β = 0 samples by re-selecting its snapshot") hides the
selection: a library holds Σ_v O(log n_v) snapshots, and choosing the right one without labelled data is an oracle
choice (RI §6.1). With β labelled samples and losses in [0, B], empirical selection among N snapshots is within
B·√(2 log(2N/δ)/β) of the best with probability 1 − δ (Hoeffding + union bound) — so the honest budget is
β ≈ 2B²log(2N/δ)/ε², not 0. Second gap: snapshots are taken when tr(S_v) doubles, so up to half of a version's
evidence is unsealed at any time; a capability acquired after the last snapshot and later degraded (revision,
contamination) is not recoverable. G1.4 as written is the tautology "a sealed function is recoverable", which TX §2.7
does not count as capability recoverability. DIRECTIVE §11 E: "Do not equate possession of a historical checkpoint
with ordinary behavioral retention".

### O5. Certified-zero admission: the region is the axis-aligned HistoryEnvelope box  [EMP-ours, C5]

G3.1/G3.3 are correct (exact zero gate on B_H ⇒ zero-fill exact; gated residual bitwise on B_H). Their *reach* depends on
geometry. E-B7 places phase 1 in an L∞ box and phase 2 on box faces (`src/clr/bench/eb07_feature_expansion.py:9,34`), the
one geometry where the bounding box is exact (0% of new inputs inside, any d). For a Gaussian history (N = 10⁴), **63-81%
of genuinely new inputs (norm above the history's 99th-percentile radius) lie inside the box** (d = 2-32), and a single
outlier per coordinate makes the box contain **100%** of new N(0, 9I) data. Then Case 1 cannot apply and VCEN falls back
to Case 2 (archive ∝ N) or to mode C (approximate). P7.2 is therefore a test of the bench's geometry as much as of the
mechanism; a sealed E-B7 variant with ball / Gaussian geometry is needed before P7.2 is read as general. (Also: for
analytic families — RFF cos, tanh — exact retention on any open set forbids any change of that family's contribution
anywhere, by the identity theorem; certified-zero families must be non-analytic gates. G3.4 is correct for regions and
too strong for finite sets, where H3-type projection learns inside the hull.)

### O6. "Bitwise on any IEEE-754 binary64 platform" overreaches  [EMP-ours, C7; CODE exact_sum.py:21-25]

`exact_sum`'s canonical routines use only correctly rounded operations (×, ÷, √, fsum), so G0+.1 holds for statistics
and for predictions of ReLU/affine features. It does not cover: evidence-based prior selection (log-dets, lgamma; G0+.2),
the routing posterior (exp; G2.3), or RFF features (cos). IEEE 754 does not require these to be correctly rounded. On
this machine numpy 2.5.4's `exp` and CPython's libm `exp` disagree in **9,373 of 200,000** arguments (4.7%), `log` in 88
(`cos` agreed on this host). Scope G0+.1/G0+.2 to "same libm/numpy dispatch (pinned in the closure, as G1.3 already
does)" or restrict protected paths to correctly rounded operations.

### O7. G0+.3 (E-B1 low-energy directions) depends on the noise prior  [THM-ours + EMP-ours, C9]

G0+.3 says "evidence maximisation drives λ_aff to the grid floor when the residual is 0", which is what P1.1 (low-energy
final mean ≥ 0.90, VCEN's "strongest" prediction, §8.1) rests on. In the NIG marginal, as λ → 0 the Occam term
½Σ log(λ/(λ + s_i)) → −∞ while the fit term −a_n log b_n saturates at −a_n log b0 once ½λ‖w‖² ≪ b0. So the
maximiser scales with the noise prior b0, not with the residual. C9 (noise-free affine data, d = 8, one column scaled
by 1e-3, the design's 9-point grid [1e-10, 1e2], a0 = 1): λ̂ = 3.2e-3 / 3.2e-6 / 3.2e-9 / 1e-10 for b0 = 1 / 1e-3 /
1e-6 / ≤ 1e-9, and the low-energy coefficient's relative error is **0.95 / 0.016 / 1.6e-5 / 5e-7**. G0+.3 holds only if
b0 is below about λ_floor × (signal energy); with an empirical-Bayes noise prior set from a non-zero noise estimate the
low-energy direction is shrunk away as in cumulative ridge. P1.1 therefore depends on an unstated hyper-parameter;
the Round-5 manifest must fix (a0, b0) for V0+ before the confirmatory run.

### O8. Exact evidence of a contaminated multiset  [THM-ours; CODE reviews/R3/SYN-VCEN/checks/check1b_bocpd.py]

G1.1 is exact for the multiset *assigned* to a version. Any detection delay longer than the commit lag writes the first
events of a new or recurring regime into the old version (VCEN's own check commits m_p − 1 = 1 batch per switch to the
current version before the spawn/switch decision fires). In a recurring stream the contamination ratio c ≈
(delay − lag)/segment length does not vanish with more data: W_A → (S_A + cS_B)⁻¹(B_A + cB_B), a permanent bias floor
∝ c‖W_A − W_B‖. Retraction exists (G1.2) but needs the raw rows, which V1/V2 keep only for W_p events. The fixed-lag
commit (L_f = 2) must exceed the detection delay, or contaminated evidence must be retracted from the pending window.

### O9. Mode choice is load-bearing and privileged-adjacent  [HYP, analytic]

Independent vs stream mode is fixed per family from knowledge of how the *evaluator* queries. In stream mode a sticky
prior overrides a distinguishing cue (prior odds 999:1 against a cue likelihood ratio of 100 gives posterior 0.09 on the
cued version), so the E-B4/E-B5/E-B9 retention predictions are claims about independent mode only, while CAM decisions
are stream mode (§1.3a). In independent mode the usage prior is not the evaluator's query prior (BENCH's Bayes routing
uses a uniform prior over K), so "the posterior is the Bayes predictor" holds only when usage frequencies equal query
frequencies. The mode-swap arm (P5.7) exists only for E-B5 `missing`; it should be run on E-B4 and E-B9 too.

## 4. What survives, with exact scope

| guarantee | survives as | scope |
|---|---|---|
| G0.1 | yes | objective level (joint ridge on the fixed registry), tolerance (float64), no per-task statement |
| G0+.1 | yes, narrowed | bitwise for statistics, W and ReLU/affine predictions in canonical mode on a platform with IEEE-correct ×, ÷, √; transcendental steps need a pinned implementation (O6) |
| G0+.2 | yes, narrowed | deterministic function of the statistics; bitwise only with pinned log/lgamma |
| G0+.3 | conditional | only if the noise prior b0 ≲ λ_floor × signal energy (O7, C9) |
| G1.1 | yes | per version, on the *assigned* (possibly contaminated, O8) multiset; partition order-dependent (stated) |
| G1.2 | yes | exact-R; bitwise in canonical mode (group accumulation) |
| G1.3 | yes | family A, whole input space, bitwise under A-DET + verified closure — for a stored snapshot, not the served predictor (O4) |
| G1.4 | no as stated | recoverability requires a selection budget β = O(B² log(N/δ)/ε²) labelled samples; unsealed evidence not covered (O4) |
| G1.5 | yes (as a non-claim) | Bayesian only; no frequentist bound; Q-SYNVCEN-4 stays open |
| G1.6 | partly | lower bounds respected; "posterior = prior on TV = 0" only asymptotically (O2) |
| G2.2 | yes | bitwise on the frozen acceptance region A_j when snapshots are served; coverage ≈ 99% of a version's own cue mass only if the cue model is correct |
| G2.3 | no as stated | replace by exact-zero (top-k) or "summed last, gap > 53 ln 2" certificates (O3) |
| G3.1 / G3.3 | yes | exact-R / bitwise on the axis-aligned box B_H; reach limited by geometry (O5) |
| G3.2 | yes | tolerance (≤ 1.5e-13 reproduced), requires full archive (O(N) bytes) |
| G3.4 | yes for regions | false for finite sample sets; stronger for analytic families |
| G4.1 | yes | finite anchor set only, tolerance, drifts with commits (stated) |
| routability rule | no | heuristic; four failure modes (O1) |

No guarantee requires oracle routing, and the design does not hide that end-to-end retention is bounded by routing
(G1.6, RI Cor R1.2). But every *retention* prediction on E-B4/E-B5/E-B9 depends on the declared independent mode and
on the cue model being well specified; neither is a theorem.

## 5. Minimal decisive Round-5 experiment (VCEN vs REX vs MLP+replay at matched total memory)

**Question.** Does versioned exact evidence with label-free routing beat a replay-trained encoder with an exact
readout (REX) and MLP+replay, *at the same total persistent bytes*, on streams with recurring conflicting regimes?

**Design.** E-B4 calib (independent queries, cue) and E-B6 long (current-regime queries, no cue) with declared schemas
for every arm (VCEN V1 declared, REX, B-RP, B-RP-L); budgets 256 KiB and 1 MiB counting all state (statistics, cue
models, snapshots, filter, archive, router); 5 sealed seeds, `clr.evalx`, mixed-context single-sample queries; tuning
≤ 4 configurations each on seed 100. Added arms that test this review's objections: VCEN with the routability rule
disabled (versions by stream history only), VCEN with a held-out D_B estimate (O1), and the mode-swap arm on E-B4 (O9).

**Primary metric** (pre-registered): E-B4 `assign_*` final mean and §11 C worst-task forgetting; E-B6 savings and
`final_on_same_regime_old_phases`; plus the RI §6.3 leak pair.

**Success for VCEN**: at both budgets, paired difference VCEN − max(REX, B-RP-L) ≥ +0.05 on E-B4 final mean **and**
≥ +0.05 on E-B6 savings, lower 95% bound > 0, with no leak flag. **Refutation**: upper bound of that difference < 0 at
either budget on either family. Everything else inconclusive. **Secondary (theory)**: the "rule disabled" arm
≥ "rule enabled" on a stream where a cue appears only after the conflict (C6 construction promoted to a bench preset)
would confirm O1.5.

## 6. Verdict

**Proceed with named changes.** Implement **V0+ then V1 first** (they carry every distinctive prediction); V2+ only
through the design's own gates; V4-V6 not before their gates open. Changes before the Round-5 freeze:
1. routability rule: prior-corrected, cross-fitted, unit-explicit, mode-aware, with raw rows kept for blocked spawns
   (O1); relabel C-SYNVCEN-4 [HYP];
2. G2.3 → exact-zero / summed-last certificate (O3);
3. G1.4 → recoverability with an explicit selection budget; report snapshots as family-A integrity of stored objects
   (O4);
4. G1.6 / C-R2ROUTE-5 row → "asymptotic"; add a cue-law equality test (O2);
5. G0+.1/G0+.2 → pinned transcendental implementation in the closure (O6);
6. NW predictions → equivalence form or pre-registered power (§2); P1.3 → refutable by version count alone;
7. E-B7 sealed variant with non-box geometry before P7.2 is read as general (O5); mode-swap arms on E-B4/E-B9 (O9);
   commit lag ≥ detection delay or pending-window retraction (O8).
