# R2-NUM on H1 (High-Dimensional Analytic Memory): numerical exactness, sufficient statistics, solvers, floating point

Reviewer: R2-NUM (session 2, Round 2). I wrote no proposal. Lens: numerical exactness, sufficient statistics,
solvers and floating point.
Version reviewed: the **final** H1 assembly, i.e. `proposals/H1/PROPOSAL.md` (21:47 UTC, `FINAL` marker 21:49 UTC),
`KB_ENTRIES.md`, `FINALIZATION.md`, `proto/hdam.py` and the experiment scripts, and `results/*.json` / `SUMMARY.md`.
The `drafts/` were not used.
All my checks ran on CPU 48, 1 BLAS thread (H1 ran with 2), numpy 2.5.4, scipy 1.18.1, importing H1's code
read-only. Scripts, JSON and console output are in `reviews/R2/checks/R2-NUM_on_H1_*`.

STATUS: COMPLETE. CPU used by my H1 checks: under 1 CPU-min (routing 1 s, solvers 44 s, compressed state < 10 s).

## 0. Verdict (summary)

**H1 is the most numerically careful of the proposals I read. Its theorems hold, its falsifications of the operator
hypothesis stand, and its exactness vocabulary needs tightening at three points.**

- **Verified** [THM-ours, H1; checked here]: T1 (for direct solves), the T2(b) identification lemma and the T2(c)
  counting bound (in bits, exact arithmetic, with V = Sym(D) or an inverse-closed block algebra), T3, T4, the T5 FD
  bound, and the T6 certificate. The certificate held in 6/6 settings, but is loose by 10⁴–10⁸ at small λ.
- **Overstated.**
  - (N1) "Exact" covers a CG solve at rtol 1e-12, and order/chunk invariance is a tolerance (≤ 1.3e-11), not bitwise.
  - (N2) "Dual ≡ primal" holds in exact arithmetic only. The byte-based hybrid keeps the dual far past N = D, where
    its error grows ∝ 1/λ (3e-6 at λ = 1e-8, N = 16D), while the primal stays at 3e-14.
  - (N3) The storage-wall premise "K = D(D+1)/2 for dense random features" fails for low-dimensional inputs. relu at
    d = 1 has K ≤ 2D + 1: an exact 121-number state replaced 861 at D = 40. RFF at d ≤ 2 has a tiny ε-rank.
- **T7 bit-exact protection holds for generic inputs.** In my check, 0 of 4,096 Gaussian or lattice inputs were
  re-routed. Its conditions carry more weight than stated:
  - inputs within rounding distance of a router hyperplane are routed to a *different block* when queried alone vs in a
    batch: 1,077 / 4,096 adversarial inputs, prediction change up to 21.7 (N4a);
  - protected weights are not persisted, so a restart re-solves them with LAPACK (N4b);
  - maps are regenerated from seeds, which fails safe via the content hash but is fragile across NumPy versions (N4c).
- **Exactness at D = 4k–65k was never compared with a reference** (N6).
- **None of this overturns H1's conclusions.** It changes the wording of guarantees ("bitwise" vs "tolerance";
  "certified-approximate" vs "exact"), and it adds three cheap hardening steps: a router margin, persisted protected
  W, and accuracy-aware dual/primal switching.

## 1. Central claims and guarantees, restated precisely

Notation as in H1 §3: fixed seeded map φ: ℝ^d → ℝ^D, S = ZᵀZ, B = ZᵀY, A = S + λI, W* = A⁻¹B,
V = span{φ(x)φ(x)ᵀ : x ∈ X}, K = dim V.

| id | H1 statement | what is actually quantified | exact / numerical | my assessment |
|---|---|---|---|---|
| T1 | any learner keeping (S, B), or the raw data, or an invertible transform of them, reproduces joint ridge on everything seen, independent of order, chunking and boundaries | fixed φ; exact arithmetic | mathematical for dense, dual, primal, hybrid, routed, arrowhead and sparse-LU; **numerical** for sparse-CG (rtol 1e-12) | correct [THM-ours, H1]. But T1/§0/C-H1-1 list "sparse-CG to tol 1e-12" among the *exact* variants, and E0's ≤ 5e-11 and "order/chunk ≤ 1.3e-11" are tolerance equalities, not bitwise (§2 N1) |
| T2(a) | an exact state of K + Dm + 1 numbers exists; routed: K ≤ D(b+1)/2 | — | mathematical | correct |
| T2(b) | an exactly joint-equivalent learner's state determines (S, B) if V = Sym(D) or V is the full block-diagonal algebra of a fixed partition | exact equivalence for every history *and every one-sample continuation*; y ∈ ℝ^m free; exact arithmetic | mathematical | **proof checked and correct.** The Sherman–Morrison slope q/(1+q) identifies zᵀA⁻¹z on a spanning set of V; inverse-closedness puts A⁻¹ in V |
| T2(c) | ≥ log₂ C(N+K−1, K−1) bits; "for dense random features K = D(D+1)/2" | multisets of K inputs with y = 0 | mathematical (bits, not reals) | counting **valid**. The premise "K = D(D+1)/2 for dense random features" was measured once, at d = 8, D = 24, relative threshold 1e-10 (`exp_storage.py span`); it fails for lower-dimensional inputs, and the ε-rank can be far smaller than K (§2 N3) |
| T3 | capacity = rank Z ≤ D facts per output = trainable parameters / m; least-squares law (1 − D/N)₊; per-fact phase transition | fixed features, linear readout, arbitrary real targets, exact retrieval | mathematical (+ Gaussian-target statistics) | correct [THM-ours, H1]. In floating point the relevant rank is the numerical rank (H1's own P14) |
| T4 | interference = z_iᵀA⁻¹z_n e_n/(1 + z_nᵀA⁻¹z_n); O(λ/‖z⊥‖²) below capacity; O(1) at saturation | — | mathematical | correct. The O(·) constant is ‖z_i‖‖z_∥‖/σ²_min(Z_old), which is benign in E3 but unbounded for ill-conditioned keys |
| T5 | ‖W′ − W*‖ ≤ δ‖B‖/(λ(λ+δ)) for the shifted FD solve | FD guarantee 0 ≤ S − QᵀQ ≤ δI [THM-src Ghashami et al. 2016] | mathematical | derivation checked: ‖A − A′‖ ≤ δ, ‖A′⁻¹‖ ≤ 1/(λ+δ). Correct |
| T6 | ‖W_t − W*‖_F ≤ ‖R_t‖_F/λ_min(A) ≤ ‖R_t‖_F/λ | the *exact* residual R_t = B − AW_t | mathematical; the implementation uses a float64-computed residual | correct; the certificate held in 6/6 of my checks, but at small λ it is loose by 10⁴–10⁸ (§2 N5) |
| T7 | routed memory, g = 0: a prediction for an input routed to an unwritten block is bit-identical, given the same binary, BLAS/LAPACK, thread count, ISA, query batching, and no hardware faults | program invariant + IEEE determinism | **bitwise**, conditional | invariant correct by code inspection ([CODE proposals/H1/proto/hdam.py:443-505]). E9: 0 / 760,900 mismatches [EMP-ours, H1]. The conditions are load-bearing in two ways H1 does not state (§2 N4) |
| T8 | finite-D RFF → Gaussian kernel at O(D^{−1/2}); D is an approximation parameter | [THM-src Rahimi & Recht 2007] | mathematical + measured | outside my lens; numbers consistent with E1-T8 |
| E6 | all nine learners give bit-identical predictions after a fresh-process reload and after resumed training | same machine, build, 2 BLAS threads | bitwise, environment-pinned | supported as measured. Not tested across thread counts, where RET-G found LAPACK solves change (≤ 6.1e-15) [EMP-ours, RET-G] |

## 2. Strongest objections

Tags: [THM-ours, H1] / [EMP-ours, H1] = H1's own proofs and runs; [THM-ours, R2-NUM] / [EMP-ours, R2-NUM] = derived or
run in this review (`reviews/R2/checks/R2-NUM_on_H1_*`).

**N1. "Exact" covers three different things in H1's text: exact in arithmetic, certified-approximate (CG), and
bitwise. Only the routed memory's protected cells reach the third.**
- T1 ("verified ... for all exact variants (dense, dual, primal, hybrid, routed, arrowhead, sparse-LU, sparse-CG to tol
  1e-12)"), §0 ("exact joint equivalence for every exact variant") and C-H1-1 count the Jacobi-PCG solve as exact.
- H1's own §2 table, correctly, calls it "certified-approximate (T6)". DIRECTIVE Part 5 §14 is explicit: an iterative
  solver with a nonzero tolerance is approximate.
- E0's loosest row (4.9e-11, wta) is that solver's tolerance, not rounding. The direct variants reach 1.4e-13 to
  2.7e-12.
- "Order/boundary free" (≤ 1.3e-11) and "order/chunk invariant" are tolerance equalities. No bitwise order test was
  run, and in float64 summation order changes the bits; the X1 review shows this on the same kind of statistic.
- *Required wording.* Use three tiers per variant (exact in arithmetic / certified-approximate with an a-posteriori
  bound / approximate with or without a bound), and state separately whether a claim is bitwise or a tolerance.

**N2. The dual (raw-data) and primal forms are "identical in exact arithmetic" (T1). In floating point each is
accurate only on its own side of N = D, and H1's byte-based switch keeps the dual far past N = D.**
[EMP-ours, R2-NUM: `R2-NUM_on_H1_solvers` a]
H1's `HybridExact`, forced dual vs forced primal; RFF D = 256, d = 16. Reference: long-double iterative refinement of
the same ridge problem on the same float64 features (residual ~1e-18). Max prediction error on 500 test points
(scale ≈ 2):

| N | λ = 1e-2 dual / primal | λ = 1e-4 | λ = 1e-6 | λ = 1e-8 |
|---|---|---|---|---|
| 128 (< D) | 7.9e-14 / 1.1e-13 | 1.2e-13 / 1.0e-11 | 5.8e-13 / **1.2e-9** | 5.6e-11 / **1.3e-7** |
| 1,024 (4 D) | 1.5e-12 / 4.3e-14 | 1.8e-10 / 6.4e-14 | **2.2e-8** / 9.6e-14 | **1.9e-6** / 4.6e-14 |
| 4,096 (16 D) | 2.5e-12 / 3.3e-14 | 1.6e-10 / 2.4e-14 | **1.9e-8** / 4.0e-14 | **3.0e-6** / 2.6e-14 |

- The rank-deficient form loses digits ∝ 1/λ. Primal is rank-deficient when N < D; the dual's Gram is
  rank-deficient when N > D. In the dual, α = (K + λI)⁻¹Y carries the components of Y in null(K) amplified by 1/λ,
  and they must cancel in W = Zᵀα.
- `HybridExact` stays dual while N(d + m) < D(D + 1)/2 + Dm, i.e. up to N ≈ D²/(2(d + m)) ≫ D: about 113,000 samples
  at D = 4,096 with d + m = 74. So it runs the dual in its inaccurate regime by design.
- At H1's own λ (≥ 1e-3 in the hybrid runs) the effect is ≤ ~1e-10 and harmless. At memorisation λ (1e-6, used in
  E2 with the *primal* `DenseExact`) it would be 1e-8 to 1e-6.
- *Fix.* Choose the form by accuracy as well as bytes: dual while N ≤ D, primal (or a QR/Cholesky of the stacked data)
  after. Or keep the dual and solve with an extra refinement step.
- "Storage-optimal" (T2c, §8.2) is therefore not "accuracy-neutral".

**N3. The storage wall (T2) is an exact-arithmetic, high-input-dimension statement. Its premise "K = D(D+1)/2 for dense
random features" does not hold for low-dimensional inputs, and the ε-span can be much smaller still.**
- *The lower bound itself is valid* (§1): the lemma, the Sherman–Morrison identification, and the counting in bits.
- *Measured.* Numerical rank of the D(D+1)/2 = 820 outer-product functions, D = 40, 6,000 Gaussian inputs
  [EMP-ours, R2-NUM: `R2-NUM_on_H1_solvers` c]:

  | features | d = 1 | d = 2 | d = 4 | d = 8 | d = 64 |
  |---|---|---|---|---|---|
  | relu, rank at 1e-12 / 1e-4 | **71 / 31** | 693 / 197 | 794 / 645 | 820 / 818 | 820 / 820 |
  | rff, rank at 1e-12 / 1e-4 | **27 / 16** | **205 / 69** | 820 / **385** | 820 / 820 | 820 / 820 |

  H1's own E1-span measurement used d = 8 (`exp_storage.py span`), where K is indeed full.
- *Exact reduction (relu).* For d = 1, every product of two ReLU features is a continuous piecewise quadratic with
  knots at the D − 1 unit thresholds. So K ≤ 2D + 1, not D(D+1)/2 [THM-ours, R2-NUM, elementary]. Building the
  T2(a) state on that span: D = 40, K = 80, **121 numbers instead of 861**. It reproduces S to 1.4e-11 relative and the
  ridge predictions to 2.3e-7 (λ = 1e-3) [EMP-ours, R2-NUM: `R2-NUM_on_H1_compressed_state`].
- *Honest caveat.* At D = 160 my SVD-thresholded basis found only 210 of the ≤ 321 directions, and reconstruction
  failed (prediction error 0.058). Exploiting a small K needs a well-conditioned basis of V (e.g. a B-spline basis),
  not a thresholded SVD.
- *RFF.* For d ≤ 2 (and at the 1e-4 level for d = 4), the exact span is full: frequencies w_i ± w_j are distinct, so the
  wall holds in exact arithmetic. But the ε-rank on the data's effective domain is tiny. An ε-exact state of a few
  hundred numbers would reproduce S, against 820.
- *Consequence.* The wall "34 GB at D = 65,536" is the exact-arithmetic, rich-input case. Whether CAM's keys are
  rich enough (H1's Q-H1-4) decides whether it applies. [HYP: for fixed d and a bounded input domain, the ε-rank of
  {φ_iφ_j} for band-limited (RFF) features is bounded independently of D; I did not measure beyond D = 40.]
- The bits-versus-reals bookkeeping (log₂ C(·) bits against 64-bit floats) and "optimal up to log/constant factors"
  are fine as stated.

**N4. T7 bit-exact protection is correct under its conditions, but two conditions carry more weight than H1 states.**
- (a) **The router is itself a floating-point computation.** r(x) = bits of sign(xP), and H1 measured only the
  last-bit effect of batch composition (≤ 8.9e-16 for routed, E6). Any input within rounding distance of a hyperplane
  can be routed to a *different block* when xP is summed in a different order. The effect is then O(1), not 1e-16.
  Measured with H1's own `RoutedBlockMemory` (D = 16,384, 8 bits, b = 64, all blocks protected), each of 4,096 inputs
  routed alone versus inside one batch [EMP-ours, R2-NUM: `R2-NUM_on_H1_routing_flip`]:
  - *Gaussian inputs (H1's E9 distribution)* and *integer lattice inputs*: 0 routing disagreements. The closest
    input-to-hyperplane margin was 2.3e-6 / 4.1e-6 relative. The predictions differ only in the last bits (≤ 2.3e-14).
    This supports T7 for generic inputs.
  - *Inputs within rounding distance of hyperplane 1* (x = g − (g·p₁)p₁ + δp₁, |δ| ~ 1e-17‖g‖): **1,077 / 4,096
    routed to a different block** when queried alone versus in a batch. Their predictions changed by up to **21.7**
    (prediction scale 29).
  - A different summation order of xP (two half-dot-products) re-routed 741 of them.
  - So the "canonical query path" condition must cover the **router's** arithmetic, not just the readout. A margin
    rule is cheap and makes the guarantee independent of the evaluation path: reject, or deterministically
    tie-break, inputs with |x·p_k| ≤ c·ε·‖x‖‖p_k‖√d at write time and at query time.
  - Such inputs are rare for continuous data. They are structural for inputs that lie exactly on a hyperplane in exact
    arithmetic (x orthogonal to a router direction, inputs built from other router directions, symmetric inputs).
- (b) **The protected weights are not persisted.** `Wl` is a cache: `state_dict` stores L, Bl and cnt, and
  `load_state_dict` marks *every* block dirty, so protected blocks are re-solved by LAPACK after a restart
  [CODE proposals/H1/proto/hdam.py:515-533].
  - Bit-identity across restarts therefore requires the same LAPACK build *and thread count*. RET-G measured LAPACK
    solves changing with thread count (≤ 6.1e-15) [EMP-ours, RET-G]. H1's E6 kept 2 threads throughout.
  - Persisting `Wl[j]` for protected blocks (b·m floats each) removes the solver from the protected dependency closure
    (DIRECTIVE Part 5 §11 A).
- (c) **Feature maps and router are regenerated from seeds, verified by a content hash** [CODE src/clr/analytic.py:72-89;
  hdam.py:523-526]. This fails safe. But NumPy's NEP 19 (fetched) does not guarantee `Generator` distribution streams
  across X.Y releases. After an upgrade the memory refuses to load instead of mis-predicting. Persisting the d·(b + bits)
  feature/router weights costs little and makes restart robust. X1 has the same hazard *without* the hash.

**N5. The CG certificate (T6) is valid, but at small λ it is uninformative.** [EMP-ours, R2-NUM: `R2-NUM_on_H1_solvers` b]
`SparseWTAMemory`, D = 512, k = 16, N = 3,000, against a long-double-refined reference:
- **The certificate held in all 6 settings.**
- The float64-computed residual agrees with the long-double residual to ~1e-6 relative, so rounding of the residual
  did not threaten validity here. This supports T6.
- The bound is loose by 10⁴–10⁸. The actual weight error was 9e-12 to 1.4e-9, while the certificate said 1.8e-7
  (λ = 1e-2), 1.6e-5 (λ = 1e-4) and 1.7e-3 to **1.1e-1** (λ = 1e-6). λ_min(A) = λ here: S is singular because
  units never win. So replacing λ by λ_min does not help.
- κ(A) reached 2.9e10, yet Jacobi-PCG converged in 57–68 iterations: the preconditioned spectrum is clustered.
- The CG variant's real accuracy is ≈ 7 × rtol (relative weight error 7e-12 at rtol 1e-12, 7e-10 at H1's default
  rtol 1e-10).
- Verdict: "certified" is honest. "Exact" (T1, E0) is not. A useful certificate at small λ needs a λ_min estimate on
  range(S) or a Gauss–Radau-type error estimate.
- A *rigorous* certificate would also add the rounding bound of computing B − AW, which is negligible here.
- Unlike X1's `AEN.solve`, H1's loop ends at `maxiter` and still reports a valid a-posteriori bound. That is a better
  failure mode.

**N6. Exactness at the scales called "practical" was not verified against a reference.**
- E0 (the joint-ridge comparison) uses D ≤ 512 and N ≤ 600. The D = 4k/16k/65k runs (E1, E4) have no joint-ridge
  reference and no residual or condition-number report.
- At D = 16,384 the dense path needed a hand-written blocked Cholesky after BLAS/LAPACK segfaults on ≥ 2^31-byte
  matrices (F13). Its stated 2e-11 agreement with LAPACK, and the D = 12,288 control, "are not recorded in `results/` or
  `logs/`" (H1-FIN's own note).
- Forward error grows with κ(A) = (λ_max(S) + λ)/λ. λ_max(S) grows ∝ N, and H1 uses λ down to 1e-6. Exactness at
  scale is therefore an extrapolation from small sizes. Every run should log the true relative residual
  ‖B − AW‖/‖B‖ and a κ estimate (one Lanczos run). That costs one extra matvec, or one pass, per solve.

**N7. "Bit-identical persistence for all nine learners" (E6) is environment-pinned.**
- Supported as measured: same machine, binary, 2 threads, same batching on reload.
- H1 deserves credit for finding and fixing the dual's Gram-rebuild blocking problem.
- But batch-versus-single predictions differ for every learner (up to 8.2e-12 for the kernel learner, 6e-7 for the
  fp32 MLP), and thread count was not varied. "Bit-identical" is therefore a property of (state, binary, threads,
  batching), not of the state. H1 says so in T7 and F10; §0 and C-H1-12 should say it too.

**N8. Smaller points.**
- T4(iii)'s "bounded as λ → 0" constant is ‖z_i‖‖z_∥‖/σ²_min(Z_old). It is benign in E3 (ratio 0.05–0.25), but can be
  arbitrarily large for nearly collinear keys (d = 8 keys, P14).
- T3's "capacity = D" is exact-arithmetic rank. The operative quantity in floating point is the numerical rank at the
  chosen λ, which H1 observes (P14) but does not formalise.
- H1 claims the hybrid is "storage-optimal" for *persistent* bytes. In dual mode its working memory holds an N × D
  feature cache (`_zc`) and an N × N Cholesky factor: 3.4 GB + 0.33 GB at D = 65,536, N = 6,400. Those determine
  practicality. This is mainly R2-CAP's lens.

## 3. Counterexamples and executable checks

All checks: `taskset -c 48`, 1 BLAS thread, H1's code imported read-only (`PYTHONPATH=src`). Commands are in each
script's docstring; outputs are `.json` and `.out` next to the script. "CE" means a counterexample to the claim as
worded; "supports" means the check came out in H1's favour.

| guarantee / claim | assumption that can fail | check (`reviews/R2/checks/`) | result | verdict |
|---|---|---|---|---|
| T7 bit-exact protection, generic inputs | router determinism | `R2-NUM_on_H1_routing_flip` | Gaussian and lattice inputs: 0 / 4,096 routing disagreements batch vs single; readout last bits only (≤ 2.3e-14) | **supports** |
| T7 "canonical query path" | inputs near a router hyperplane | same | 1,077 / 4,096 near-plane inputs re-routed batch vs single; prediction change up to 21.7 (scale 29); 741 re-routed by a split-order dot product | **CE**: violating the condition is O(1), not last-bit |
| T7 across restarts | protected W not persisted; LAPACK thread determinism | code reading [CODE hdam.py:515-533] + RET-G [EMP-ours] | protected blocks are re-solved on load; RET-G: thread count changes LAPACK solves | hazard (not run: would need > 1 thread) |
| T1 "dual ≡ primal" | rank deficiency of the form in use | `R2-NUM_on_H1_solvers` a | dual error ∝ 1/λ once N > D (1.9e-6 at λ = 1e-8, N = 4D); primal ∝ 1/λ once N < D (1.3e-7) | **CE** to numerical equivalence; harmless at H1's λ ≥ 1e-3 |
| T6 certificate | float64 residual; λ vs λ_min | same, b | holds in 6/6 settings; loose by 10⁴–10⁸ (bound 0.11 vs actual 9e-10 at λ = 1e-6); float64 vs long-double residual agree to ~1e-6 | **supports** validity; uninformative at small λ |
| T2 premise "K = D(D+1)/2 for dense random features" | input dimension, ε-rank | same, c; `R2-NUM_on_H1_compressed_state` | D = 40: relu d = 1 K = 71–80 (≤ 2D + 1), rff d = 1 ε-rank 27, d = 2 205, d ≥ 8 full 820; exact 121-number state reproduces S to 1.4e-11 (D = 40). At D = 160 my naive basis failed (0.058) | **CE** to the premise for low-d inputs; **supports** T2 for d ≥ 8 |
| T2(b)–(c) lemma and counting | — | proof reading | valid as stated (bits; exact arithmetic; V = Sym(D) or block algebra) | **supports** |
| T5 FD bound | — | proof reading | ‖A − A′‖ ≤ δ and ‖A′⁻¹‖ ≤ 1/(λ + δ) hold | **supports** |
| E0 "exact" incl. sparse-CG | iterative tolerance | code reading [CODE exp_exactness.py:63-72] | the CG row (4.9e-11) is the tolerance | wording (N1) |

## 4. Most decisive discriminating experiment (pre-registrable)

**E-NUM-H1: "Can a bitwise-protected analytic store coexist with shared generalisation, under realistic numerics?"**
H1's own recommendation (§8.3) rests on the routed memory being the only "forgetting impossible" mechanism, and §8.4
on structured features. The decisive test combines both and stresses the numerical conditions of T7.

- **Learners, matched on total persistent bytes** (feature and router weights included):
  - (a) H1 hybrid: protected routed cells (g = 0) for facts declared protected, plus an unprotected dense exact model
    over TPR or RFF features for everything else;
  - (b) dense exact RFF ridge;
  - (c) MLP + reservoir replay;
  - (d) X1 AEN (hat, log growth).
- **Stream.** Compositional stream (H1's `compositional_nonlinear` generator or BENCH's E-B equivalent), 10⁴ task
  shifts, ≥ 10⁶ samples, recurring and changed mechanisms. After 10 % of the stream, 10⁴ facts are declared protected.
  Five seeds; tuning on a separate seed.
- **Integrity gates for T7** (pre-registered; failure is reported, not hidden). Protected predictions are compared
  bitwise:
  - (i) across 5 batch compositions through the canonical path;
  - (ii) after a fresh-process restart with OPENBLAS_NUM_THREADS = 1 and = 4, with protected W **persisted** vs
    **re-solved**;
  - (iii) under a router-margin audit: the fraction of protected inputs with min_k |x·p_k| < 64·ε·‖x‖‖p_k‖.
  - Prediction: (i) and (ii) with persisted W give 0 mismatches. Re-solved W at a different thread count gives
    > 0 mismatches if RET-G's finding transfers. Any protected input inside the margin is a T7 hazard.
- **Primary outcome** (one-sided, paired over seeds). H1's hybrid *passes* if all three hold:
  - held-out-combination R² ≥ dense exact ridge − 0.02;
  - worst-task forgetting F_worst (§11 C) ≤ dense exact ridge's;
  - 0 protected mismatches under gates (i)–(ii) with persisted W.
  It *fails* if protection forces a held-out R² loss > 0.05 (H1's E4 routed result predicts this for pure routing),
  or if any persisted-W mismatch occurs.
- **Numerical reporting for every exact learner at every checkpoint:** true relative residual, a κ estimate, and the
  deviation from a long-double-refined reference on 10³ probes (N6).

## 5. What is genuinely complementary / worth adopting

1. **T2(b)'s identification argument** (the Sherman–Morrison slope reveals zᵀA⁻¹z) is a clean tool for lower bounds
   on any "exact" learner's state. The counting bound is valid. Use it with K replaced by the *reachable* (and, in
   practice, numerical) span.
2. **The hybrid raw → statistic switch** as a storage policy, made numerically safe: switch on accuracy, not only on
   bytes (N2), and count working memory.
3. **The routed memory's program invariant (T7)** is the only bitwise "cannot change" mechanism among H1's learners. It
   is worth adopting as a protected store, with three hardening steps:
   - persist the protected blocks' solved weights;
   - route with a margin: flag or deterministically resolve inputs whose |x·p| is within a rounding bound of a
     hyperplane, and canonicalise the query path (N4);
   - persist feature and router weights, not seeds.
4. **Per-block content hashes** (`block_checksums`) and **feature-map content hashes on load** are the right integrity
   primitives. X1 lacks the latter (X1 review O6).
5. **The a-posteriori certificate (T6)** is the right way to use an iterative solver: report ‖R‖/λ_min. Add the
   rounding term of the residual computation and the κ estimate (N5, N6).
6. **"Structure beats dimension"** (TPR features beating D = ∞) is outside my lens. Numerically it is attractive:
   smaller D, so smaller κ and cheaper exact solves.

## 6. The 17 questions of DIRECTIVE Part 5 §10

1. **What exactly is preserved?**
   - Dense, dual and hybrid: the sufficient statistic (S, B), or the raw data, of every sample seen. Predictions are
     joint ridge on all data, to tolerance (T1, N1). No prediction is individually preserved.
   - Routed memory: blocks receiving no write keep bit-identical arrays, and their predictions are bit-identical under
     T7's conditions plus N4.
   - FD and diagonal: only approximations of S.
2. **What may change?** Every prediction of the dense and arrowhead variants, whenever joint ridge moves (T1/T4). In
   the routed memory: blocks receiving data, and the global block of the arrowhead (which couples all cells).
   Protected blocks are frozen: zero plasticity there.
3. **Which guarantees are mathematical?** T1 (for direct solves), T2 (with its V conditions), T3, T4, T5, T6 (for the
   exact residual), and the T7 program invariant. I checked T2(b, c), T4 and T5 line by line.
4. **Which are numerical approximations?**
   - Every equality to joint ridge (tolerance ≤ 5e-11 at D ≤ 512; unverified at 4k–65k, N6).
   - Sparse-CG (certified-approximate).
   - FD (bounded).
   - Diagonal (unbounded).
   - Bitwise claims (T7, E6) hold only on a pinned binary, thread count and query path.
5. **Which claims rely on privileged routing?** None uses task identity: the LSH router is data-independent and
   content-based. But T7's protection relies on the router being bit-stable for protected inputs (N4a). E9's protected
   blocks were chosen from known stored facts, so protection itself is an oracle decision about *which* cells to
   freeze.
6. **Unseen examples?**
   - Dense and kernel: ridge generalisation, converging to the kernel limit (T8).
   - Routed: an unseen input in an unvisited cell gets an untrained block, so its prediction is 0. Held-out R² drops
     to −0.11 at B = 256 [EMP-ours, H1].
   - Numerically, unseen-input predictions are as accurate as the solve (N6).
7. **Contradictory evidence?**
   - Dense: least-squares averaging, i.e. joint optimum (T1, F11).
   - Routed: averaging inside a cell. A protected cell rejects contradicting data entirely, so a wrong protected fact
     is preserved bitwise forever.
   - Retraction is not implemented. Subtraction would be tolerance-exact only (see the X1 review, O9).
8. **Mechanism changes and later returns?** Not addressed. The dense memory averages. A routed memory could version
   regimes only if the router separated them, and it is data-independent.
9. **Representations saturate?** T3/E2: dense collapses per fact at N = D (26 % within 1e-2 at 1.1 D, as predicted).
   Routed degrades per cell (balls-in-bins). Numerically, novelty ‖z⊥‖² falls to 1e-30, i.e. rounding, at N ≥ D, and
   the Sherman–Morrison identity error rises to 6e-8 [EMP-ours, H1 E3].
10. **Noisy observations?** Ridge is appropriate for Gaussian noise. Under memorisation (λ → 0), noise is stored
    exactly: capacity is spent on noise. Larger λ trades capacity for conditioning (E2).
11. **1,000–10,000 shifts?** E4 has 100 tasks, E5 50; nothing longer. The statistic does not grow with N, but κ does
    (∝ N/λ), so fixed-tolerance accuracy degrades unless λ scales with N (N6). The routed memory's untouched cells are
    unaffected by any number of shifts. That was measured over 10⁶ facts (E9).
12. **Shared representations need to change?** Impossible by design: φ is fixed and content-hashed. A new φ needs the
    raw data (F9). H1 offers only the hybrid's raw phase as a window.
13. **Real persistent memory complexity.**
    - Dense: 8(D² + Dm) bytes as stored (34 GB at D = 65,536). The lower bound (T2) applies *only* when K = D(D+1)/2,
      which needs rich inputs (N3).
    - Dual: 8N(d + m).
    - Routed: 8B(b² + bm).
    - Arrowhead: + g² + Bbg.
    - Not counted: the dual's active working memory N·D + N², and the seeds-versus-weights trade-off (N4c).
14. **Active computation complexity.**
    - Dense: O(dD + Dm) per query, 2D² per update, D³/3 per solve. Measured 29 s at D = 16,384 with 2 threads; no
      residual reported.
    - Routed: O(d(bits + b) + bm) per query, b³/3 per dirty block.
    - CG: iters × nnz, with iters ∝ √κ.
15. **Can it outperform simple replay?**
    - On E4/E5, exact dense or kernel ridge beats the 2 × 256 MLP + full replay at matched bytes [EMP-ours, H1]. The MLP
      had one architecture and a 4-point grid; H1 says this itself.
    - For pure memorisation, replay is more storage-efficient (0.52 kB versus 16.4 kB per fact, T3d).
16. **Can it generalise to novel combinations?** Dense and kernel: 0.90 held-out R² on comp. TPR features: 0.918.
    Routed: no (−0.11 at B = 256).
17. **Does it truly learn neural parameters?** Only the linear readout (Dm parameters), as a closed-form function of
    the statistics. The nonlinear features are random and fixed. It is a random-feature / kernel machine.

## 7. Proposed KB entries

For `kb/claims.md`:
- [C-R2NUM-9] H1 T2(b)–(c) is valid as stated. The Sherman–Morrison slope q/(1+q) of the post-update prediction
  identifies zᵀA⁻¹z on a spanning set of V, so an exactly joint-equivalent learner's state determines (S, B) when V is
  Sym(D) or an inverse-closed block algebra. Multisets of K inputs with y = 0 then force ≥ log₂ C(N+K−1, K−1) bits.
  The bound is in bits for an exact-arithmetic learner; no float learner meets its premise exactly — [THM-ours]
  reviews/R2/R2-NUM_on_H1.md §1, N3
- [C-R2NUM-10] H1's routed memory does not persist the solved block weights: `load_state_dict` re-solves every block,
  protected ones included, with LAPACK [CODE proposals/H1/proto/hdam.py:515-533]. Bitwise protection across restarts
  therefore depends on solver and thread-count determinism (RET-G: thread count changes LAPACK solves by ≤ 6.1e-15).
  Persisting protected W removes the dependency — [CODE] + [EMP-ours, RET-G]
- [C-R2NUM-11] H1 T1/§0/C-H1-1 count the Jacobi-PCG solve (rtol 1e-12) among the "exact" variants. It is
  certified-approximate (H1 §2, T6), and E0's loosest agreement (4.9e-11) is that tolerance. E0's order/chunk
  invariance (≤ 1.3e-11) is a tolerance equality, not bitwise — [CODE proposals/H1/proto/exp_exactness.py:63-72] +
  results/E0_exactness.json
- [C-R2NUM-12] HDAM dual and primal forms are equal only in exact arithmetic. With H1's `HybridExact` (RFF D = 256), the
  dual's prediction error vs a long-double reference grows ∝ 1/λ once N > D: at N = 4D, 1.5e-12 (λ = 1e-2) up to
  1.9e-6 (λ = 1e-8). The primal stays ≤ 1e-13, and the reverse holds for N < D. H1's byte-based switch keeps the dual
  up to N ≈ D²/(2(d+m)) ≫ D — [EMP-ours] reviews/R2/checks/R2-NUM_on_H1_solvers.json a
- [C-R2NUM-13] In H1's routed memory, inputs within rounding distance of an LSH hyperplane are routed to different
  blocks depending on query batching: 1,077 / 4,096 such inputs, prediction change up to 21.7 (scale 29), versus
  0 / 4,096 for Gaussian or lattice inputs. T7's "canonical query path" must include the router — [EMP-ours]
  reviews/R2/checks/R2-NUM_on_H1_routing_flip.json
- [C-R2NUM-14] The span K = dim span{φφᵀ} that sets H1's exact storage wall is below D(D+1)/2 for low-dimensional
  inputs. At D = 40 the numerical ranks were: relu d = 1: 71; d = 2: 693; d ≥ 8: 820. RFF d = 1: 27; d = 2: 205.
  For 1-D relu features, K ≤ 2D + 1 (continuous piecewise quadratics), and an exact 121-number state reproduced
  S (861 numbers) to 1.4e-11 — [THM-ours] + [EMP-ours] R2-NUM_on_H1_solvers.json c,
  R2-NUM_on_H1_compressed_state.json
- [C-R2NUM-15] H1's CG certificate ‖W − W*‖_F ≤ ‖R‖_F/λ held in 6/6 settings (WTA D = 512), with float64 and
  long-double residuals agreeing to ~1e-6. It was loose by 10⁴–10⁸ (bound 0.11 vs actual 9e-10 at λ = 1e-6). The CG
  variant's actual relative weight error was ≈ 7 × rtol — [EMP-ours] R2-NUM_on_H1_solvers.json b

For `kb/open_questions.md`:
- [Q-R2NUM-3] For a routed protected store, what router-margin policy (reject, duplicate-store, or deterministic
  tie-break for inputs within a rounding bound of a hyperplane) makes T7's bitwise guarantee independent of the query
  path's summation order? (R2-NUM_on_H1.md N4a)
- [Q-R2NUM-4] What is the ε-rank of V = span{φφᵀ} for CAM's actual encoder outputs? It, not D(D+1)/2, sets the exact
  (and the ε-exact) storage wall (R2-NUM_on_H1.md N3; H1 Q-H1-4)

For `kb/disagreements.md`:
- [D-R2NUM-3] H1: "exact joint equivalence for every exact variant (≤ 5e-11), bit-identical persistence for all nine
  learners" vs R2-NUM: "tolerance equality (sparse-CG is certified-approximate, not exact); bit identity is a property
  of (state, binary, thread count, batching), not of the state; protected W is not persisted" — open (resolvable by
  rewording + persisting protected W)
