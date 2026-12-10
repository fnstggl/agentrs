# Critique of Team RD: transported heads and immutable feature families

**Verdict label: same-family critic.** Team K critic, 2026-12-10. Discovery mode. The prompt is saved verbatim in
`TRACE_PROMPT.md`.

**What I read.** Primary artefacts only:
* `teams/RD/THEORY.md`, `PROPOSAL_RD{1,2,3}*.md`, `SYNTHESIS.md` and `PROPOSED_REGISTRY_EDITS.md`;
* `rdlib.py`, `run_e1.py`, `run_e3.py`, `run_e4.py` and `test_rdlib.py`;
* `lab/streams.py` and `lab/data.py`;
* the RD rows of `lab/LOG.jsonl` (b8aab54891da, a1af36a32d17, b32e290d3b3f, 9f73532fa745, 794087e88fc6, 5466da9f6b79);
* the raw `teams/RD/runs/e1_*.json`, including iff-ce / iff-lat / iff-rand s0, which finished after RD's handback and
  are not yet recorded.

**What I ran.** Everything ran on CPU 103, single-threaded, each script ≤ 118 s wall.
* `scripts/theory_checks.py` and `scripts/theory_check_t4b.py`: counterexamples to, and corrections of, the theory.
* `scripts/feat_rand.py`, `head_rand.py` and `head_rand_extra.py`: these re-create RD's random-feature arms from the
  seeds in `run_e1.py`.
  * The exact head over the 8 random families reproduces RD's `iff-rand` "oracle" **per task, to 3 decimals**, so the
    re-creation is faithful.
  * Features went to my scratch directory and are not in the repo.
* RD's `test_rdlib.py`: 4/4 pass.

Every E1/E2 number below is **one seed (s0)**. Each per-arm mean is over 4,000 validation images (SE ≈ 0.007). Each probe
value is over 1,000 images (SE ≈ 0.015).

---

## 1. Kill argument

**The programme's deployed (archive-free) heads are beaten by the lab's own trivial learner.** That learner is a
pre-declared *random* dictionary of the same width with an exact cumulative ridge head (Thm 7.5, which RD cites).

Final accuracy, averaged over the 8 trained tasks, at r = 8, same λ rule (λ = n/1000):

| learner | archive? | head state (fp32) | final avg |
|---|---|---|---|
| **8 random c=16 families (2048-d), declared at t = 0, exact head** | no | 17.6 MB | **0.4035** (scales fixed on task 0: 0.4038) |
| iff-res, linN head (best learned IFF-T) | no | 17.6 MB | 0.344 |
| iff-lat, linN | no | 17.6 MB | 0.333 |
| iff-ce, linN | no | 17.6 MB | 0.321 |
| iff-rand, linN (same random families, *grown* with transport) | no | 17.6 MB | 0.311 |
| **random mono CNN (720-d), frozen, exact head** | no | 2.4 MB | **0.326** (my run; RD's mono-rand is queued, not run) |
| mono-ft + TAH (linN) | no | 2.4 MB + 0.7 MB old encoder | 0.270 |
| mono-rep own head (replay 2,000 imgs) | 6.16 MB raw | 2.4 MB | 0.316 |
| mono-rep + TAH linN | 6.16 MB raw | 2.4 MB | 0.357 |
| iff-res "oracle" (needs archive) | all 31,500 past images (96.8 MB raw) | 17.6 MB | 0.438 |
| mono-joint own head (unbounded replay) | all | — | 0.459 |

**Why this kills the programme.**
* At equal width, equal head bytes and *zero* training compute, declaring the random families up front beats every
  archive-free IFF-T variant by **0.06-0.08**.
* The random 720-d CNN beats TAH-on-fine-tuning by **0.056**.
  * TAH is ahead only through row 4 (0.452 vs 0.444).
  * From row 5 it is behind: 0.390 vs 0.407 at row 5, 0.270 vs 0.326 at row 8.
* Pre-declared random also dominates iff-res linN at every row: 0.607 / 0.595 / 0.526 / 0.498 / 0.448 / 0.425 / 0.404
  against 0.548 / 0.508 / 0.453 / 0.438 / 0.398 / 0.360 / 0.344 for rows 2-8.
* The decomposition is the core of the kill:
  * **growth + linN transport costs ≈ 0.09.** Pre-declared random (no transport) scores 0.4035; the same random
    families grown with linN score 0.311.
  * **feature learning buys only ≈ 0.03** at equal transport: 0.344 / 0.321 against 0.311.
  * So the deployed design loses more to its own growth mechanism than it gains from learning.
* RD's own RD-4 says the archive-free head cannot recover the learned part beyond linN.
  * The only route to the learned features' value (oracle 0.438) is an archive.
  * With an archive, plain replay with joint training (0.459) is already ahead.
* This is the SDC "E-Fix" / RanPAC / ACIL pattern that SYNTHESIS B6 flagged as "the hypothesis our E1 must try to
  falsify". E1 contains the falsifying control: the iff-rand "oracle". It was mislabelled as an oracle, which hid it.
* Single seed. But the gap (0.4035 vs 0.344 = 0.06) is more than 5 SE of an unpaired difference, and it holds at
  every row.

## 2. Prior art (identifiers checked against arXiv / Crossref today)

* **RD-1(a).** This is the kernel-inclusion lemma, applied to finitely supported signed measures. The lemma: a linear
  functional that vanishes on ∩ ker gᵢ is a combination of the gᵢ (textbook, e.g. Rudin, *Functional Analysis*; no
  DOI checked).
  * Delta: the support restriction (RD-1.2) and the ridge-statistic packaging. These are correct but elementary.
* **RD-2(a,b) and RD-5.** These are the standard-form transformation of general-form Tikhonov regularisation:
  * Eldén 1982, "A weighted pseudoinverse, generalized singular values, and constrained least squares problems", BIT
    22:487-502, DOI 10.1007/BF01934412;
  * Hansen 1998, *Rank-Deficient and Discrete Ill-Posed Problems*, SIAM, DOI 10.1137/1.9780898719697.
  * RD-5 (Λ′ = TΛTᵀ) is the change-of-variables rule for a quadratic penalty. No delta.
* **RD-2(d) / E3.** Computing the within-class scatter from streamed sums and using it as a metric is already
  published:
  * Deep SLDA (Hayes & Kanan, arXiv:1909.01520);
  * FeCAM (arXiv:2309.14062);
  * RanPAC's Gram decorrelation (arXiv:2307.02251).
  * No delta beyond the M-invariance remark.
* **RD-4: most important.**
  * **"lin" and "linN" are Anderson's factored-likelihood ML for monotone missing data** (Anderson 1957, JASA
    52:200-203, DOI 10.1080/01621459.1957.10501379):
    * regress the missing block g on the always-observed block τ, using the complete cases (here, the current task);
    * then set Σ̂_gg = TᵀΣ̂_ττT + Σ̂_e and Σ̂_gτ = TᵀΣ̂_ττ.
  * **RD-4b's "irretrievable Σ e yᵀ" is the non-identifiability of Cov(g, y | τ) in statistical matching.** g and the
    old labels y are never jointly observed, because label sets are disjoint across tasks.
    * linN is the **conditional independence assumption (CIA)**.
    * References: Rubin 1986, JBES 4:87-94, DOI 10.1080/07350015.1986.10509497; D'Orazio, Di Zio & Scanu 2006,
      *Statistical Matching*, Wiley, DOI 10.1002/0470023554.
  * That literature also gives *bounds* on the unidentified covariance from positive-semidefiniteness, which RD
    could use.
  * Delta: applying this to feature-block growth under an exact class-incremental head. The theory itself is not new.
* **TAH (PROPOSAL_RD3) is DPCR** (arXiv:2503.05423, ICML'25, checked in the HTML).
  * TSSP: least squares old→new on current-task data, ε = 1e-9.
  * Then W = (ΣΦ̂_old + Φ_t)⁻¹(ΣĤ_old + H_t), with Φ̂ = PᵀΦP and μ̂ = μP.
  * TAH adds a bias, ε = 1e-3·n and the linN charge. It **omits DPCR's class-wise projection and normalisation**,
    worth +4.7 and +5.5 A_f in DPCR's Table 4 (40.86 → 45.56 → 51.04).
  * Delta, verifiable: linN's residual charge (+0.06 in E2; see §4 for whether it is just regularisation).
* **Other drift-compensation work:**
  * SDC (arXiv:2004.00440);
  * LDC (arXiv:2407.08536; projector trained on current data only);
  * EFC (arXiv:2402.03917);
  * ADC (arXiv:2405.19074);
  * FeTrIL (arXiv:2211.13131);
  * **AdaGauss** (arXiv:2409.18265, NeurIPS'24). It trains an old→new adapter on current data, pushes samples from
    each old class's Gaussian through it, and recomputes the mean *and covariance*. This is a published *nonlinear*,
    class-conditional estimator of exactly the second-moment transport RD treats as linear-only. RD does not cite or
    compare it.
* **Iscen et al., "Memory-Efficient Incremental Learning Through Feature Adaptation"** (arXiv:2004.00713). It stores
  old feature vectors and learns an MLP map old→new. This is latent archive + learned transport, i.e. the TAH/FMH-LA
  hybrid. Not cited.
* **Backward-compatible representations:**
  * BCT (arXiv:2003.11942) and FCT (arXiv:2112.02805), both cited by RD;
  * **BT²** (arXiv:2211.03989, ICCV'23): it *appends* dimensions through a basis transformation while keeping
    compatibility. This is the retrieval analogue of IFF-T growth. Not cited.
* **RLS with changing regressors.**
  * The RD-4a block identities are the augmented normal equations of order-recursive least squares (textbook adaptive
    filtering; I checked no DOI).
  * Analytic CL with a fixed regressor map is ACIL (arXiv:2205.14922).
  * No delta.

## 3. Validity audit

### 3a. Theorems (counterexamples in `scripts/theory_checks.py`, `theory_check_t4b.py`)

| claim | verdict | evidence |
|---|---|---|
| RD-1(a) iff | **correct as stated** (weighted histories, arbitrary real targets). **Conditional** for ordinary unit-weight one-hot data: there the "only if" can fail. | K-T1: on M = {0, 1, √2} with τ = (1, z), (S, B, n) is injective on unit-weight histories (0 clashes over 4,096 histories), so φ′ = z², which is non-linear on M, *is* exactly transportable. On {0, 1, 2}: 324 clashes. |
| RD-1(b), (c) | correct | substitution / the same kernel argument |
| RD-1.1 | **wrong as worded** ("not affine on span τ(M)") | K-T2: binary support, g = z³ invertible and non-affine on ℝ, yet transport is exact. Correct statement: "no T with g∘τ = Tτ *on τ(M)*", which also contradicts RD-1.2's own one-hot example as worded. |
| RD-1.2, 1.3 | correct | — |
| RD-2(a) | correct | algebra checked |
| RD-2(b) | **formula wrong**, qualitative claim correct | K-T3: the precision is λ(MᵀM)⁺ = λMᵀ(MMᵀ)⁻²M, not λ(MMᵀ)⁻¹. The latter is k×k and gives the wrong ridge solution in an orthonormal row-space basis. |
| RD-2(c) | correct with conditions | Needs square invertible M, a non-singular population Gram, and λ/n → 0. `run_e1`/`run_e3` hold λ/n fixed (λ = n/1000, λ ∝ trace), so the "asymptotic M-invariance" is only approximate in RD's own runs. The statement is also a tautology for linear M. |
| RD-2(d) | correct | It is streaming LDA. |
| RD-3(a), (b), (d) | correct | counts C(36,4) = 58,905 and C(34,2) = 561 check |
| RD-3(c) | correct with conditions | It assumes τ is exact and ‖g‖ ≤ R on both h and ĥ. Lipschitz constants of conv families make it vacuous in practice. |
| RD-4(a) | correct | identities verified |
| RD-4(b) | correct as **non-identifiability** (the proof needs a τ-collision; the general case follows from RD-1's kernel argument) | "Cannot learn how new features help old classes" (and C-RD-4) **overclaims**. Non-identifiable ≠ inestimable: under any prior in which labels depend on inputs, the Bayes estimate is not zero (next row). |
| RD-4(c) | **wrong** | K-T4: old z = {0, 1, 1, 2}, g = z², T = least squares *on old data* (best case, Σeτᵀ = 0). A point-mass prior on "class A = the two z = 1 points" is symmetric under same-τ swaps, yet E[Σ_A e \| state] = −1. K-T4b: even under the *uniform prior over all histories with the same (S, B, n)*, 85 % of 703 non-trivial fibres have a non-zero posterior mean (max \|1.70\|). With T fitted on current data (as in `rdlib`), the toy's Σ_old e = 10 (extrapolation). linN is the CIA, not a minimax or Bayes choice. |
| RD-4(d) | correct | K-T6 numeric check |
| RD-5 | correct (trivial) | K-T5 at λ = 30: max prediction difference 0.073 with `rdlib`'s re-imposed λP, 1e-15 with Λ′ = AᵀΛA. **Not implemented** (`solve` always uses λP). **Not tested**: `test_reparam_..._predictions_preserved_with_transported_prior` uses λ = 1e-9 and never transports Λ. The test name claims a check that does not exist. |

Other theory-to-evidence overreach:
* **THEORY §4.** "E2 = RD-4's prediction (label-correlated residual)". B's error was never split into extrapolation
  (T fitted on current data) and Σ e yᵀ, so this is unverified.
* **LDC Table 5.** "explained by RD-4d" is over-read:
  * the gaps are within the reported ±2.1-3.0 std;
  * with CaSSLe, MLP 34.9 vs linear 35.0;
  * linear + ReLU is *less* expressive than linear, not more.
* **SYNTHESIS B1.** "RD-1 explains why there is no third option" is over-read. RD-1 is worst-case exactness; it says
  nothing against estimators with a prior.

### 3b. Experiments

* **Leakage.** None found in the deployed heads.
  * The archive (`Gold`, `Zold_new`) feeds only "oracle" and `relerr`.
  * The probe's λ is chosen on a split of the probe's train data.
  * The head's λ is fixed a priori.
  * Trivial: f0's scale is computed on held-out train images. This is irrelevant, because the probe standardises.
* **"Oracle" is not what it claims.**
  * It is a fixed-λ ridge refit on the archive: joint for the *head only*.
  * It is not an upper bound on linear decodability: in mono-joint, own head 0.459 > oracle 0.449.
  * For iff-rand it needs no archive (random families can be declared at t = 0, giving the same 0.4035), so labelling it
    "reference only / needs the data" hid the strongest archive-free baseline.
* **Unfair or missing baselines.**
  * **The stale baseline is degenerate.**
    * Its old-task accuracy is exactly 0.000 on all 7 old tasks at r = 8 (≤ 0.014 at any row).
    * Its 0.096 is the current task's 0.77 divided by 8.
  * **Missing archive-free baselines:**
    * a frozen random encoder + exact head (0.326 / 0.4035, above);
    * a frozen task-0 encoder + exact head (ACIL, SDC E-Fix);
    * NCM + SDC;
    * DPCR with CIP.
  * **Bytes.**
    * IFF-T's statistic is 17.6 MB fp32 (35.2 MB as the float64 `rdlib` actually holds), against 6.16 MB of replay.
      The equal-byte `mono-rep --mem 5500` is queued, not run.
    * TAH needs 2.4 MB plus a 0.7 MB copy of the previous encoder. No 1,000-image (3.1 MB) replay arm exists.
  * **Capacity.**
    * "Conv params matched" (189k vs 184k) hides a head of 2,048 vs 720 features: 2.8× the head parameters and 7.4×
      the head state.
    * The held-out probe also compares 2,048-d against 720-d.
  * **Equal-compute joint reference.** mono-joint is equal-steps (fair), but only for the 720-d CNN. There is no joint
    reference for the IFF architecture.
* **Scope.** One seed. Nothing yet supports C-RD-4 or H-B5 at the level stated in PROPOSED_REGISTRY_EDITS.

### 3c. Load-bearing numbers recomputed from raw `runs/*.json`

| number | recomputed | source |
|---|---|---|
| mono-ft linN final 0.270 | mean([0.07, 0.08, 0.23, 0.178, 0.334, 0.274, 0.434, 0.562]) = **0.27025** ✓ | matches LOG b8aab54891da |
| stale 0.096 | 0.0962 = 0.77 / 8; old tasks **0.000** ✓ | — |
| fraction of the old-task gap closed, 0.93 → 0.60 | 0.9317 → 0.6011 ✓ | Because stale = 0, this is just linN_old / oracle_old (0.229 / 0.380). |
| iff-res linN / oracle / zero | 0.3443 / 0.4380 / 0.1005 ✓ | matches LOG 9f73532fa745 |
| iff-rand oracle | 0.4035, per task identical, **re-created from scratch** | `head_rand.py` |

## 4. Simplest explanation

### The gain 0.096 → 0.270

1. **It is recovery from a degenerate comparator, not a gain.**
   * Old tasks go from 0 to 0.229, paid for by the current task falling from 0.77 to 0.562.
   * Against a non-degenerate archive-free head on the *same architecture*, TAH loses: 0.270 against the frozen
     random 0.326.
   * Fine-tuning damages the representation for this head faster than transport repairs it. TAH is ahead through
     row 4 and behind from row 5.
2. **Mechanism: fine-tuning drift here is mostly affine, and ridge is affine-equivariant.**
   * On current data, resid_frac is 0.046-0.099.
   * An affine map fitted on current data undoes most of the drift. This is DPCR's TSSP, worth +8.7 A_f in DPCR's own
     ablation.
   * No new information about old classes is created.
3. **The linN − lin gap (+0.06) is plausibly just more ridge.**
   * The charge adds nΣ̂_e to S and leaves B untouched.
   * It barely moves S (S relerr 0.474 vs 0.474 at t = 1; 0.094 vs 0.086 at t = 7), yet it lifts accuracy by 0.06.
   * That is the signature of regularising low-variance directions. Not tested.

### The rising held-out probe

1. **IFF arms: mostly dimension.**
   * Random families alone rise 0.466 → 0.609. That is **79 %** of iff-res's rise to 0.648, and 83 % of iff-ce's
     rise to 0.639.
   * The advantage of learned over random families at equal dimension is +0.03-0.04 (full probe).
   * In the 10-shot probe it is +0.036 at r = 1 and only +0.012 (res) to +0.026 (ce) at r = 8. **It shrinks; it does
     not compound.**
   * The 10-shot rise from r1 to r8 is smaller for learned families (+0.016 / +0.030 / +0.032) than for random ones
     (+0.042).
   * Per-family probes are flat (iff-res 0.494 → 0.477). No later family beats the first.
2. **mono-ft: generic CIFAR features learned early, plus noise.**
   * The full probe goes 0.548 → 0.599 at r2, then hovers at 0.59-0.62 (within 2 SE), then jumps +0.036 at the last
     row only.
   * The 10-shot probe is 0.316 at r2 and 0.321 at r8: flat.
   * All 20 held-out classes share a CIFAR-100 superclass with a trained class (20/20): this is near transfer.
   * There is no control for "the same CNN trained on one task for the same steps".

## Ranked objections, with the cheapest resolving experiment for each

1. **Archive-free IFF-T and TAH are dominated by a pre-declared random dictionary with an exact head (kill).**
   * Experiment, cost ≈ 0: relabel the iff-rand "oracle" as an archive-free arm.
   * Add a frozen-after-task-0 mono encoder + exact head: one task of training, ≈ 3 CPU-min.
   * Report seeds 0-1, which are already queued.
   * Rule: if every learned archive-free arm is below random-declared at equal bytes on 2 seeds, discard H-B1 and H-B2
     in this regime.
2. **The headline is measured against a degenerate stale head.**
   * Experiment: restate E2 against random-frozen (0.326) and task-0-frozen exact heads. No new training for the first.
3. **RD-4(c) is false and C-RD-4 overclaims.**
   * Experiment: re-run mono-ft s0 saving per-task encoders (≈ 20 CPU-min), then offline:
     * (i) split B's error into extrapolation (T fitted on the archive, diagnostic only) and Σ e yᵀ;
     * (ii) test a class-conditional nonlinear estimator (SDC kernel, or AdaGauss-style sampling through a small
       current-data MLP) against linN on B relerr and old-task accuracy.
4. **The rising probe is dimension plus early generic learning.**
   * Experiment: report the learned − random probe at equal dimension per row, with a bootstrap CI over the 1,000
     validation images, on ≥ 3 seeds.
   * For mono, add a "train on task 7 only, same steps" probe (≈ 3 CPU-min).
5. **The linN gain may be regularisation.**
   * Experiment: on the saved features from item 3, sweep λ for lin and linN, choosing it on a split of the current
     task's train data.
6. **Bytes and capacity are not matched.**
   * Experiment: run `mono-rep --mem 5500` (queued) and a 1,000-image replay arm against TAH. Report head parameters and
     state alongside conv parameters.
7. **Theorem errors: RD-1.1 wording, the RD-2(b) formula, RD-2(c)'s λ/n condition, RD-1(a)'s weighted-history
   hypothesis.**
   * Resolution: text fixes. The checks are in `scripts/theory_checks.py`.
8. **RD-5 is neither implemented nor tested, but the test name claims it.**
   * Resolution: a λ = 30 test (K-T5 shows the 0.073 vs 1e-15 contrast).
9. **LDC Table 5 is over-read.**
   * Resolution: drop the claim, or quote the std.
10. **Everything is one seed.**
    * Resolution: seed 1 (queued).
