# ADV-EMP on CRISP (SYN-WILD) — Round 4 adversarial review, executable-counterexample lens

Reviewer ADV-EMP (session 2; authored no design and no proposal). Design: `reviews/R3/SYN-WILD/DESIGN.md`,
`PREDICTIONS.md`, prototypes `checks/crisp0.py` (CRISP-0, pre-registered), `checks/crisp0b.py` (CRISP-0b/0c, post hoc)
and harness `checks/run_checks.py` — all imported read-only, never edited (`run_checks.build` is wrapped in memory to add
one reviewer variant). Checks: `reviews/R4/checks/ADV-EMP_on_CRISP_*.py`; raw outputs `reviews/R4/checks/ADV-EMP_out/`;
tables `ADV-EMP_out/SUMMARY.md`. Every number is [EMP-ours], dev seeds 6-8 (BENCH families; the designers used 0-5) or
6-7 (synthetic worlds), CPU 50/55, 1 thread, in-process harness — **not** the independent evaluator, not sealed seeds,
single reviewer (README rule 7 rerun needed).

---------------------------------------------------------------------------------------------------------------------

## 1. Faithful restatement

CRISP deploys f(x) = Σ_global Φ_b(x)W_b + Σ_local g_b(x)Φ_b(x)W_b over **exact float64 sufficient statistics** of every
observation (no raw rows). The input space is partitioned task-agnostically by leader clustering into a **region
ledger** of boxes c ± τh; each region carries a certificate (reference outputs on 32 seeded audit points, affine
reference weights for a closed-form sup bound, a band ε_k). Per batch (§1.3): assign points (inside & consistent →
join; inside & inconsistent → conflict, old function held; outside → new region); pool (W⁺ = joint ridge on the current
basis); if a pooled update moves a certified region beyond its band, anchor / pin (banded mode) or **seal** the global
blocks (sealed mode); if outside points misfit, **grow** a local block of centred ReLU random features gated on a
dilated box of those points minus every historical region, so its features are exactly 0 on every past row (Case 1);
re-certify regions that received data; (W4) MDL consolidation. Post hoc (CRISP-0b/0c, §8.3): fixed box scale with
τ ≤ 3, region-local noise, metric-aware band ε = max(ε_min, κ·sd, √0.005·std_k(y)), growth against the median local
noise, sealing at the first *growth* with the batch's global move reverted (0c).

Claims: G1 sealed region invariance (bitwise on all of R, not on samples); G2 Case-1 exactness (evidence = exact joint
statistics on the expanded basis; relies on "every observed point lies inside some box, boxes never shrink"); G3 banded
certificate (closed-form grade exact; **sampled grade only a monitor**); G4 capability-level bound by exchangeability:
a fresh input falls in the calibrated box with probability ≥ m/(m+1), "distribution-free and dimension-free"; G5
recoverability of the joint solution; G6 no archive; G7 growth bounded by interference/misfit events, not experiences
[HYP]. Distinctive result staked (§8.4): region-level, archive-free, bitwise retention of E-B7 phase-1 on fresh inputs
while acquiring phase 2 (CRISP-0c sealed, seeds 3-5: 100% bitwise, phase-2 0.70). Declared open problem: no
pool-vs-isolate rule works on both E-B7 and E-B3 (D-SYNWILD-1, Q-SYNWILD-6). Round-5 predictions (PREDICTIONS §B):
B1.1-B12.1, BC.1-BC.3 (notably B3.1-B3.2 no fragmentation on E-B3, B7.1 bitwise E-B7, B8.1-B8.2 "0 local blocks and
bytes(h10000)/bytes(h100) ≤ 1.1" on E-B8, BC.2 ≥ 95% coverage, BC.3 fresh-input sup ≤ 2ε_k in ≥ 99% of regions).

## 2. Pre-registration audit

- **No frozen hash.** PREDICTIONS.md records no sha256 at its freeze. The earliest fixed point is commit `a687526b7`
  (2026-12-08 23:35:16 UTC), *after* every check had run (run_prereg 23:04-23:15, post hoc to 23:36). Its current sha256
  is `a915e7ab4894b4b0d80f592553a13bfa5d034662ddfed9b3fcfddbefd2e433b1`, identical to the committed version (no change
  since). The statement "written before any check touched an E-B family" is therefore **unverifiable** from the
  repository; it rests on the team's log (PROGRESS.md). Recommendation: every Round-5 prediction file gets a hash in the
  coordinator's log before the first sealed run.
- **Declared amendments:** the pre-run split of A7.1/A7.4 into banded/sealed (stated 23:01, before the first run at
  23:04 — again only by the log); §C (post-hoc confirmation predictions for CRISP-0b on seeds 3-5, written after seeds
  0-1 ran) and the §C-addendum (C7.5 for CRISP-0c, written after 0b sealed failed C7.2). These are honest, but the
  headline result is the **second** post-hoc operator revision scored on 3 seeds; the pre-registered operator (CRISP-0)
  failed A7.1-banded, A7.2, A7.4, A3.3, A3.4, A3.7.
- **DESIGN §1.3 describes the post-hoc operator** (F1-F4, revert) as the design, while the §B Round-5 predictions were
  written before F1-F4 existed; the design's own "Step 0" makes the decision rule a gate that has not been passed.
- **Trivial or control predictions:** B2.1 ("no advantage", with a refutation that would only signal a bug), B4.2 and
  B5.1's indistinguishable half (leakage controls), B6.1's W2 half (predicted failure), A7.6 (a prediction about
  ridge), BC.1 (an implementation-correctness test of G1, true by construction when its premises hold).
- **Scope-limited predictions:** B8.2 ("0 local blocks, bytes ratio ≤ 1.1") was never run by the designers (no E-B8
  cell exists in `checks/out*`); BC.3 is about sampled-grade regions, which the design itself calls a monitor.

## 3. Strongest objections, each with an executable counterexample

### O1. The pool-vs-isolate decision: confirmed unsolved on fresh seeds; a misfit/evidence trigger cannot tell a compatible stream from a new structure, and the closest simple rule is post hoc (`ADV-EMP_on_CRISP_poolrule.py`)

*Construction.* The designers' harness and learners, fresh dev seeds 6-8, scored against the design's own Step-0
criterion (DESIGN §6: E-B7 calib phase-1 forgetting_max ≤ 0.005 with phase-2 ≥ 0.70, AND E-B3 calib forgetting_max ≤
the pooled W0's with ≤ 1 local block). Rules: the designers' CRISP-0 (W2), CRISP-0b, CRISP-0c, and one written by this
reviewer to test whether a two-line rule exists — **EV-pool**: no certificate constraint before the first growth (pure
pooling), grow iff ≥ 4 points lie outside every region and the exact log marginal likelihood of the model expanded by the
candidate local block beats the current one (Bayes factor > 1, from sufficient statistics only, no noise reference);
seal at the first growth with 0c's revert. Two diagnostics of it: a burn-in (no growth before n ≥ #global features)
and, **post hoc**, a threshold of 100 nats chosen from the seed-6 Bayes-factor logs and declared, with a prediction,
before any seed-7/8 Bayes-factor log was read (`ADV-EMP_out/ADV-EMP_notes.log`; the seed-7/8 E-B7 scores of the
un-thresholded rule had been seen). The declared prediction (Step 0 passes on seeds 7-8) holds on the seed mean
(E-B7 phase-2 0.712) but not per seed (0.630 on seed 7).

*Results* [EMP-ours; seeds 6 / 7 / 8]:

| rule | E-B7 phase-1 forgetting_max | E-B7 phase-2 (mean) | E-B7 bitwise | E-B3 forgetting_max (W0: 0.132 / 0.063 / 0.085) | E-B3 local blocks | E-B3 final (W0: 0.934 / 0.928 / 0.943) | Step 0 |
|---|---|---|---|---|---|---|---|
| CRISP-0 (W2, pre-registered) | ≤ 0.0006 | 0.106 / 0.184 / 0.051 (0.11) | 3/3 | 0.096 / 0.095 / 0.085 | 1 / 0 / 0 | 0.931 / 0.910 / 0.943 | fails E-B7 (acquisition) and E-B3 s7 |
| CRISP-0b / 0c (post hoc) | ≤ 0.0006 (0c) | 0.685 / 0.683 / 0.855 (0.74) | 3/3 | 0.167 / 0.121 / 0.085 (0b) | 0 / 0 / 0 | 0.923 / 0.912 / 0.943 | fails E-B3 (2/3 seeds above W0) |
| EV-pool (Bayes factor > 1) | ≤ 0.0006 | 0.680 / 0.674 / 0.850 (0.73) | 3/3 | — | ≥ 8 (cap 8; 2-12 more refused) | −0.763 / 0.266 / −0.365 | fails E-B3: seals at batch 1 / 49 / 5 |
| EV-pool + burn-in (s6) | — | — | — | 0.231 | 8 (seal at 65) | 0.721 | fails E-B3 |
| **EV-pool, threshold 100 nats (post hoc)** | ≤ 0.0006 | 0.658 / 0.630 / 0.794 (0.69) | 3/3 | = W0 (identical) | 0 / 0 / 0 | = W0 | E-B3 passes by construction; E-B7 phase-2 0.006 below the bar; 1.7 MB vs 4.4-8.2 MB for 0c |

(The uncapped EV-pool cell on E-B3 seed 6 was killed after ~15.5 CPU-min with resident memory up to 0.98 GB — the
evidence matrix kept growing; the capped variant shows why.)

*Characterisation.* The log Bayes factors logged by EV-pool make the failure quantitative. E-B7: phase-1 tests
−7 … −25 nats, first phase-2 tests +3,365 / +3,523 / +5,122, later phase-2 growths +5 … +1,012. E-B3 (a compatible,
stationary stream): 6-20 of 31 tests positive per seed, maximum 41-84 nats. The tensor family's *approximation* error
on a new task exceeds the noise by a large factor, so every in-sample misfit-versus-noise trigger — CRISP-0b's
region-local noise, the Bayes factor, any κ·σ rule — fires on E-B3 as it must on E-B7. What separates the two families
is magnitude (two orders), not sign, and only for the *first* phase-2 batches: a threshold between them exists on
these seeds (100 nats), but its margin on E-B3 is < 2× (max 84 nats with the burn-in), it starves E-B7's later growth
(phase-2 0.63-0.79), and it is a global one-shot switch: after the seal every later compatible task is isolated, so a
stream that needs isolation once and pooling afterwards would defeat it [HYP]. Conclusion: D-SYNWILD-1 confirmed on
fresh seeds; a rule that works on both must judge *generalisation* of the candidate block (e.g. dormant candidate
statistics scored prequentially on the region's next batches) rather than in-sample misfit — untested.

### O2. "Region, not sample" protection is exactly as wide as the boxes, and the boxes do not deliver the m/(m+1) coverage (`ADV-EMP_on_CRISP_coverage.py`, `_regions.py`)

*Construction (smallest world).* E-B7 in miniature: capability A (640 rows) where the truth is exactly affine,
then capability B where it adds a nonlinear term, so the affine global block must seal and B must grow a local block.
A's distribution and delivery are varied: i.i.d. Gaussian (the exchangeable case G4 is about), the same rows
delivered as a sweep along a random direction, Student-t(3); d ∈ {4, 16}; B either well separated from A ("gap") or
adjacent ("near": B's support starts where A's ends). Prototypes: CRISP-0c sealed (the design's headline variant) and
CRISP-0 sealed (pre-registered). Dev seeds 6-7.

*Results* [EMP-ours; `SUMMARY.md` §"CRISP coverage"]:
1. **Coverage is below the claimed bound and falls with dimension.** Fresh i.i.d. draws of A inside A's boxes
   (CRISP-0c; claim ≥ 640/641 = 0.998): d = 4 0.977-0.988 (i.i.d.), 0.975-0.997 (sweep), 0.955-0.970 (t3);
   d = 16 0.908-0.916, 0.921-0.945, 0.843-0.885. The bound needs a score fixed independently of the calibration points;
   leader clustering fits centre and scale on the same batch and CRISP-0b/0c cap τ at 3 (F1), so neither
   "distribution-free" nor "dimension-free" holds as implemented (the designers flag the first, G4 "assumptions that
   CRISP-0 does not yet meet"; the dimension dependence is new). CRISP-0's unbounded slack joins give 0.992-1.000 by
   ballooning into 1-6 regions.
2. **The Case-1 invariant behind G2 is violated by F1.** With τ capped, the outside points that create a region are
   not all inside its box: 0.2-0.6% of A's stream rows ended outside every box (CRISP-0c, d = 16 and t3). In these runs
   no later gate covered them, so the evidence still equalled the recomputed statistics (relative error ≤ 7e-16 in all
   48 runs); the proof's premise is nevertheless false for the post-hoc operator, and an exactness test belongs in the
   library's test suite (the designers' own §6 test 1 would catch it).
3. **Sealed retention = coverage.** In every CRISP-0c run, 100% of A's *covered* fresh inputs were bitwise unchanged
   after B (G1 holds exactly where its premises hold). Uncovered inputs are protected only if no later gate reaches
   them: in the "near" world 3/12 CRISP-0c runs changed uncovered A inputs (bitwise 0.60 / 0.92 / 0.997 of them;
   |Δf| up to 1.46; A's normalised forgetting 0.042 and 0.012 — above the §29 L3 worst-task bound 0.02) although the
   truth on all of A's support never changed. CRISP-0 sealed (pre-registered) lost bitwise retention of A in 14 of
   24 runs (it seals at the first interference, after the affine block had already moved inside its bands; A's
   forgetting 0.02-0.88 in the gap world, 0.01-11.6 in the near world).

*The same failure on the lab's own E-B7 generator, with one knob changed* (`ADV-EMP_on_CRISP_regions.py`; dev seeds
6-7). Preset **gap** = calib with r2 = 1.1 instead of 1.6 (the ramp between the old affine relation and the new
nonlinear one is narrower; r1, r3, every other knob, the zero history mode and the phase-1 truth are unchanged: the
truth is exactly affine on the whole inner box ||x||∞ ≤ 1, where every phase-1 input lies). Phase-2 local gates are
the dilated boxes of phase-2 batches (1.5× half-widths) minus the phase-1 *region boxes*; with r2 = 1.1 they reach
into the inner box wherever leader clustering left it uncovered. Scored between the end of phase 1 and the end of the
run on (a) the designers' own fresh phase-1 inputs (dev_anchor ∪ sealed, 3,072 per seed), (b) the same inputs widened
about each capability's centre by 1 + s, clipped to the inner box (covariate shift, truth unchanged), (c) 4,000
uniform inner-box points [EMP-ours]:

| E-B7 preset, CRISP-0c sealed | fresh phase-1 inputs bitwise unchanged | phase-1 forgetting_max (R² drop) | widened s = 0.25 / 0.5 / 1.0: bitwise, forgetting_max | inner box: bitwise, forgetting_max | phase-2 R² |
|---|---|---|---|---|---|
| calib (designers' world), s6 / s7 | 1.000 / 1.000 | 0.000 / 0.000 | 1.000 all; 0.000 all | 1.000; 0.000 | 0.684 / 0.683 |
| **gap (r2 = 1.1)**, s6 / s7 | **0.991 / 0.996** | **1.162 / 0.688** | 0.977-0.865, 4.19-6.47 (s6); 0.989-0.929, 0.60-2.40 (s7) | 0.954 / 0.934; 0.28 / 0.17 | 0.698 / 0.534 |
| gap, CRISP-0b banded, s6 / s7 | 0.000 / 0.000 (banded: no bitwise claim) | 1.162 / 0.687 | 0.000; 0.60-6.47 | 0.000; 0.28 / 0.17 | 0.698 / 0.534 |

On calib the result of the design reproduces on fresh seeds, and it is robust to covariate shift inside the inner box
(phase-2 gates stay at |x_i| ≥ 1.35): 100% bitwise on every input set although phase-1 region boxes cover only
55-72% of the inner box. On gap, 0.4-0.9% of the designers' own fresh phase-1 inputs fall inside a phase-2 gate and one
phase-1 capability per seed loses 0.69-1.16 of R² (A7.1/C7.5/B7.1 bound: 0.005), worse under the mildest widening.
The certificates are not violated — BC.3 held on 100% of the regions here — because the damaged inputs lie *outside*
every certified box. Region protection is box protection; the capability is protected only where boxes cover its
support and no later gate overlaps it. Fix candidates: exclude from new gates a margin around old regions, or the
convex hull / a coverage envelope of each old capability; gate new blocks by the *new* data's support only, without
dilation; test coverage of the old capability (BC.2) before trusting G1 as a capability claim.

*BC.3 on fresh points (misspecified bands).* Reconstructing f_ref,k exactly for every certified region (reference
reconstruction error ≤ 9e-15) and measuring sup |f_end − f_ref,k| on 256 fresh uniform points of each box: E-B3 calib
CRISP-0 (Bayesian κ·sd bands) 75/75 regions within 2ε (max ratio 1.65), CRISP-0b 137/137 (max 1.82); E-B7 calib
CRISP-0c 104/105 (one region at 5.7 ε: 98.0% in seed 6, below BC.3's 99%), E-B7 gap 100%. So the sampled grade —
although formally a monitor that anchors on the points it checks — did not under-protect off its audit points in
these runs; the misspecification problem of the Bayesian bands is over-protection (the designers' finding), not
silent drift.

### O3. On a long stationary stream the region ledger and the certificate work grow with the number of shifts, not with mechanisms, and the operator cannot reach the horizons it predicts for (`ADV-EMP_on_CRISP_growth.py`)

*Construction.* E-B8 (stationary global function, a new public descriptor per task) with CRISP-0b configured as the
designers configured E-B3 (evidence-selected descriptor tensor family, D_shared = 128, banded, growth on); dev seed 6;
h100 to the end, h1000 under a 15-CPU-min cap. B8.2 predicts 0 local blocks and bytes(h10000)/bytes(h100) ≤ 1.1;
the designers never ran E-B8 (no E-B8 cell in `checks/out*`).

*Results* [EMP-ours]:
- **Local blocks: 0** on h100 (100 shifts, 3 `new_mech` tasks) and on h1000 up to the cap — B8.2's block half holds.
  It also means no capacity was added for newly introduced mechanisms (acquisition of those rests on the pooled,
  anchored tensor block; not scored here).
- **Regions grow linearly with shifts:** 1.24 per shift on h100 (124 at shift 100), 1.38 per shift on h1000 (166 at
  shift 120), with no sign of saturation — every task's new descriptor is a new location in [x, e] space. Ledger bytes
  grow by ≈ 1.1-1.4 KB per shift (h100 6.69 → 6.79 MB; h1000 13.10 → 13.25 MB). [HYP, arithmetic] At this rate
  h10000 adds ≈ 13 MB of ledger and (with E-B8's Mmax = 22 at h10000) a 2,838-dimensional tensor evidence of ≈ 32 MB,
  so bytes(h10000)/bytes(h100) ≈ 45/6.8 ≈ 6.6, far above 1.1 — even at fixed Mmax the ledger alone would give ≈ 2.9.
- **Certificates bind on almost every batch of a compatible stream:** violation batches 5 by shift 10, then +2 per
  shift from shift ~40 (174 of 240 batches by shift 120): the metric-aware bands keep the pooled tensor update from
  moving old regions on a stream where nothing ever conflicts — C-SYNWILD-7's over-protection, now with CRISP-0b's
  bands and on E-B8.
- **Compute:** 1.0-1.1 s per event at D = 1,290 (h100); at D = 1,806 (h1000) 2.3 s per event at the start rising to
  5.5 s by shift 80-120 (certificate checks over a growing ledger, 13 anchoring solves per violated batch). The 15-min
  cap stopped h1000 at event 240 of 2,000 (shift 120 of 1,000): a full h1000 seed needs ≥ 3 CPU-h, h10000 (D = 2,838,
  ~13,000 regions) is out of reach of the dense prototype. The designers' compute note (rank-B Cholesky updates) is
  necessary but not sufficient: per-batch certificate work is O(R).

## 4. Which guarantees survive, with exact scope

| claim | status after this review | exact scope |
|---|---|---|
| G1 sealed region invariance | **survives exactly where its premises hold**: 100% bitwise on covered inputs in every CRISP-0c run (synthetic 24/24; E-B7 calib 2/2 incl. 4,000 uniform inner-box points and widened inputs) | bitwise, on the certified *boxes* (and on any input that no later gate reaches), same kernels and batch shapes; not on a capability's support (O2) |
| "region-level, archive-free, bitwise retention of phase 1 on fresh inputs" (§8.4) | reproduced on E-B7 calib with fresh seeds 6-8 (phase-1 forgetting ≤ 0.0006, 3 × 3,072 inputs bitwise); **fails** on E-B7 with r2 = 1.1 (forgetting 0.69-1.16) | E-B7 calib geometry (gap between old support and dilated new gates) |
| G2 Case-1 exactness | statistics equal the recomputed ones to ≤ 7e-16 relative in all 48 synthetic runs; its premise ("every observed point inside a box") is **false** for the post-hoc operator (τ cap): 0.2-0.6% of rows outside every box | float64 tolerance; exactness currently by luck of geometry, not by invariant |
| G3 banded certificate | closed-form grade: not attacked; sampled grade held within 2ε on 558/559 regions on fresh points (BC.3 98.0% in one seed) | sampled = monitor, as the design says |
| G4 m/(m+1) coverage | theorem correct as stated (fixed score, exchangeable); **not delivered** by the prototype: 0.84-0.99 vs 0.998, lower in d = 16 and under heavy tails | requires split calibration and an uncapped score |
| G5 recoverability, G6 no archive | true by construction (evidence only added; no raw rows) | — |
| G7 growth bounded by interference events | local blocks: 0 on E-B8 up to 120 shifts (holds); **regions** grow linearly with shifts (1.2-1.4 per shift), so total state and per-batch work grow with experience | measured to shift 120 of E-B8 h1000 |
| B8.2 bytes ratio ≤ 1.1 | projected ≈ 6.6 (≈ 2.9 at fixed descriptor size) [HYP, arithmetic from measured rates] | — |

## 5. Minimal decisive Round-5 experiment

The design's distinctive claim is capability retention *without an archive* while acquiring new nonlinear structure;
REX's is "the same effect from replay + exact head". A single pre-registrable experiment separates them:
- Worlds: E-B7 calib, E-B7 with r2 ∈ {1.1, 1.3} (gap sweep), E-B7 overlap, and E-B3 calib (the compatible stream),
  10 sealed seeds each, through `clr.evalx`; one CRISP rule frozen on tuning seeds before any sealed seed (Step 0).
- Arms at matched strict persistent bytes (CRISP's own final bytes, ≈ 3-8 MB on E-B7): CRISP sealed, CRISP banded,
  REX-0 (byte-matched), MLP + reservoir replay (byte-matched), pooled W0 on CRISP's final basis (same statistics, no
  certificates).
- Primary metrics: worst phase-1 capability forgetting on fresh inputs (§11 C), phase-2 / shell R², E-B3
  forgetting_max and novel_zero_shot, and the fraction of fresh old-capability inputs covered by certified boxes (BC.2).
- CRISP succeeds iff on every E-B7 variant its worst phase-1 forgetting ≤ 0.005 AND phase-2 ≥ REX − 0.10 AND on E-B3
  forgetting_max ≤ W0's + 0.01 with novel ≥ W0 − 0.03. Refuted if any E-B7 variant (including r2 = 1.1) exceeds
  0.005 worst phase-1 forgetting, or if E-B3 falls below the pooled W0. REX/replay must show phase-1 forgetting
  > 0.05 on E-B7 for the comparison to favour CRISP at all (dev: replay −0.85 phase-1 final, CALIBRATION.md).

## 6. Verdict

**Proceed with named changes — do not proceed beyond E-B7/E-B3 until they are in.** The certified-region idea is the
only construction in the lab that has shown archive-free, bitwise retention of an old capability on fresh inputs while
acquiring a new nonlinear relation, and this review reproduced it on fresh seeds. But the guarantee is box-shaped, the
boxes are produced by an operator whose decision rule is unsolved, and the state grows with shifts.
Named changes, in order:
1. **Gate geometry (O2):** new local gates must exclude a margin (or a coverage envelope) around every old region, not
   only the boxes; drop the 1.5× dilation or make it stop at old regions; add BC.2 (coverage of old capabilities' fresh
   inputs) as a reported metric and the r2 = 1.1 E-B7 variant as a standing test.
2. **Restore the invariants:** split calibration for boxes (G4), no τ cap or a cap that never leaves a creating point
   outside its own box (G2); add the designers' own Case-1 recomputation test to the library suite.
3. **Pool-vs-isolate (O1):** freeze one rule on tuning seeds before Round 5 and test it on E-B3 variants (rough,
   n_train 128) and E-B7 (calib, gap, overlap) together; the thresholded evidence rule of O1 is the cheapest candidate
   (it equals pooled W0 wherever nothing crosses the threshold) but must be re-derived on tuning seeds, and a
   prequential (held-out) growth test should be compared with it.
4. **Ledger growth (O3):** merge regions (W4) or bound R by a covering criterion; make certificate checks incremental
   (only regions touched by the batch's influence); re-test B8.2 at h1000 before claiming constant memory.
Implement first: `regions.py` with split calibration + margin-excluding gates, then the sealed operator on E-B7 (calib,
gap, overlap); keep banded mode and W3-W5 for later.
