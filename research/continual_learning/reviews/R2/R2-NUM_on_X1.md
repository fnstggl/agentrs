# R2-NUM on X1 (Additive Evidence Networks): numerical exactness, sufficient statistics, solvers, floating point

Reviewer: R2-NUM (session 2, Round 2). I wrote no proposal. Lens: numerical exactness, sufficient statistics,
solvers and floating point.
Version reviewed: `proposals/X1/PROPOSAL.md`, `APPENDIX_PROOFS.md`, `KB_ENTRIES.md`, `proto/*.py` and
`proto/results/*` as committed at `905b8d2d8` (files dated 2026-12-08 10:03–12:59 UTC).
All checks ran on CPU 48 (CPU 45 before the lane change; no check ran there), 1 BLAS thread, numpy 2.5.4,
scipy 1.18.1, Python 3.12.16. Scripts, JSON and console output are in `reviews/R2/checks/R2-NUM_on_X1_*`.

STATUS: COMPLETE (22:1x UTC). CPU used by my X1 checks: about 3.4 CPU-min, plus 6.5 for the stopped solver check.

## 0. Verdict (summary)

**The mathematical core is correct. The exactness language is overstated for floating point, and several
generalisations go beyond what is proved.**

- **Correct as proved** [THM-ours, X1; checked]: Theorem 1 (for objective-exactness, real non-negative weights, the
  whole data universe), Cor 1, the pole argument of Cor 2, Props 1–4, and Prop 5 for `tile`. Prop 2 (lazy
  materialisation) is even bitwise exact for `tile` evidence.
- **Overbroad** (O2):
  - F7 ("non-quadratic losses have no finite additive statistic") is false: unknown-variance Gaussian and quartic
    losses are exactly additive.
  - "Iff" is about the objective, not the joint solution.
  - Cor 2's "no bounded additive state for trainable hidden units" holds only in exact arithmetic over a continuum of
    inputs. On finite alphabets, exact; on bounded parameter regions, ε-exact. A 25-number additive state reproduces a
    tanh unit's joint objective to 4.5e-9.
- **Numerically** (O1, O3, O9):
  - G1 is a CG-tolerance equality whose error scales with κ ≈ 1.4·n/λ. At X1's λ = 1 the prediction error vs a
    refined reference is ≈ 1e-10. At λ = 1e-4 it is 8.9e-7 at the same "converged" relative residual of 1e-12. With
    20,000 samples and λ = 1e-4 the PCG hits `maxiter` (residual 2.2e-8), and the code uses the result silently (O3).
  - G2/G3/merge/retraction hold only to tolerance; weights differ in every entry after a task permutation.
  - Bitwise versions are achievable. I verified canonical order + exactly rounded accumulation + cold solve +
    canonical dot order (O1).
- **Two composability hazards the prototype does not guard against:**
  - pruning with the lazy registry re-materialises pruned keys with zero history (predictions off by 1.68; tombstones
    fix it, O4);
  - inexact admission makes the evidence indefinite, and PCG still reports success (O5).
- **Persistence hazard:** offsets are regenerated from seeds without a content hash (O6).
- **Net:** X1's own conclusion stands, that exactness buys uniform retention and not accuracy. Its guarantees should
  be restated as "exact in exact arithmetic; float64-tolerance by default; bitwise under the stated canonicalisation".

## 1. Central claims and guarantees, restated precisely

Notation follows `APPENDIX_PROOFS.md`. A weighted dataset is a finite family {(d_i, w_i)} with real w_i ≥ 0, and
L_D(θ) = Σ w_i ℓ(θ; d_i). F = span{ℓ(·; d) : d ∈ 𝒟} modulo constants, where 𝒟 is the whole data universe.

| id | X1 statement | what is actually quantified | exact/numerical | my assessment |
|---|---|---|---|---|
| Thm 1 | an additive state S = Σ w_i s(d_i) ∈ ℝ^m is *objective-exact* (S(D)=S(D') ⇒ L_D − L_D' const.) iff dim F ≤ m | all pairs of non-negatively, **real**-weighted finite datasets over the **whole universe** 𝒟 (including inputs never seen); s arbitrary (no regularity) | exact arithmetic | **proof correct** [THM-ours, checked here]. "For every future dataset" adds nothing: objective-exactness for D (take E = ∅) is equivalent to it. The "iff" is about reproducing the **objective mod constants**, not about reproducing the joint **minimiser** (§2 O2(b)) |
| Cor 1 | squared loss, y free: finite exact additive state iff h(x;θ) = Σ_j φ_j(x) g_j(θ); then (A, b) suffice for any parametrisation g | needs ≥ 2 values of y per x; universe 𝒳 infinite for the "only if" to bite | exact arithmetic | **correct** |
| Cor 2 | one trainable tanh unit has infinite separation rank ⇒ trainable hidden units admit no finite exact additive state | requires infinitely many distinct reachable inputs; exact arithmetic | exact arithmetic | proof (pole argument) **correct**, but the conclusion is false on any finite input universe and is not robust to ε-approximation (§2 O2, check E/F) |
| Prop 1 | RLS = joint ridge; interference kernel φ(x′)ᵀP_tφ(x); λP_t → Π_null(A) | linear-in-parameter models | exact arithmetic | correct (standard) |
| Prop 2 | a feature that is zero on every past input can be zero-padded exactly; lazy materialisation satisfies this | the premise "zero on every past input" is certified only by the registry's "never seen" bit | exact, and **bitwise** for the padded blocks | **correct and confirmed** (check (a)); breaks when composed with pruning unless keys are tombstoned (§2 O4) |
| Prop 3 | statistics of (φ, ψ) are a function of (A, b) for all histories iff ψ ∈ span φ; for one history iff ψ restricted to it is in the span | "all histories" version: correct. "particular history" version: not operational, since checking the premise needs the history | exact arithmetic | correct for "all histories" |
| Prop 4 | pruning (sub-blocks) and linear re-mixing (TᵀAT, Tᵀb) are exact | statistics of the pruned/re-mixed head | exact (sub-blocks also bitwise) | correct as a statement about statistics; **not implemented** in the prototype; unsafe with the lazy registry (§2 O4) |
| Prop 5 | nnz_upper(A) ≤ D(L·levels·2^r + 2) per tile family; D bounded by covering numbers | `tile` basis only | combinatorial | bound holds for tiles (measured 27 vs bound 258 per feature at t = 1000); **no bound is stated for the `hat` basis that X1 now recommends** (§2 O8) |
| Prop 6 / G2 | state after a multiset of data is independent of presentation order; replicas merge exactly (CRDT) | IEEE float64 | **exact arithmetic only** | false bitwise for b (tile) and for A and b (hat); merge is not associative in float (§2 O1) |
| G1 | AEN predictor = ridge on all data with the current ledger "up to the solver tolerance"; hence R_AEN[t,i] = R_jointridge[t,i] | fixed ledger, or families admitted in `log` mode | numerical: Jacobi-PCG, relative residual ≤ 1e-12 | tolerance equality, measured ≤ 7.6e-10 absolute [EMP-ours, X1]; the §0 bullet "exact equality with joint ridge" drops the qualifier (§2 O3) |
| G3 | weights are a deterministic function of the persisted state | the prototype persists (A, b, registry, ledger), **not w**; the run warm-starts CG | numerical | tolerance only, ≤ 6.8e-10 measured [EMP-ours, X1]; reproduced at ≤ 1.3e-10 here; bitwise only with the fixes of O1 |
| G4 | exact prune and linear transport | | exact arithmetic | see Prop 4 |
| G5 | head plasticity: a one-feature posterior moves by n_new/(n_new+n_old+λ) | one isolated feature, unit activations | exact arithmetic | correct (and it is inertia, as X1 says) |
| G6 | memory bounded by covering numbers | | combinatorial | "bounded" is not "small": no saturation in Exp1b; the registry (≈ 1.3 ints per evidence float) is not counted in "persistent floats" |

## 2. Strongest objections

Ranked by how much they change what X1 may claim. Tags: [THM-ours, X1] = X1's proof; [THM-ours, R2-NUM] = derived in
this review; [EMP-ours, X1] = X1's run; [EMP-ours, R2-NUM] = my check in `reviews/R2/checks/`.

**O1. "Exact", "order-invariant", "mergeable" and "restart-safe" hold in exact arithmetic only. In float64 they are
tolerance equalities, and the §0 summary drops that qualifier.** [EMP-ours, R2-NUM: `R2-NUM_on_X1_float_order`]
Exp1 stream, seed 0, 100 tasks, X1's own `aen.py`. Every model is mapped to a canonical (sorted-key) feature order
before comparing.
- *Evidence.* `tile` A holds integer counts, so it is bitwise order-invariant (0 of 448,106 entries differ under a task
  permutation or 7-sample re-batching). b is not: 1,646 of 10,682 entries differ after a permutation and 2,543 after
  re-batching (≤ 4e-14 relative). `hat` A differs in 222,135 of 1,114,881 entries (≤ 9e-16 relative).
- *Registry.* Index assignment depends on order: 10,679 of 10,682 keys get a different column index after a
  permutation. The CSR column order therefore differs, and so do the CG rounding paths.
- *Weights.* A 1e-14 perturbation of b changes **every** weight, by up to 1.3e-11 (tile) or 8.8e-11 (hat), because
  the CG stopping point moves. Solving the same canonical system twice is bitwise identical (deterministic, 1 thread).
  The permuted model's native column order versus canonical order differs by up to 1.5e-11 / 5.7e-11.
- *Warm start.* A warm-started weight vector (the run's path) and a cold solve of the same evidence differ by up to
  1.3e-10 / 8.0e-10. G3's "weights are a deterministic function of the persisted state" is therefore false for the
  in-run weights. The prototype does not persist w (`AEN.save` stores A, b, registry and families only;
  [CODE proposals/X1/proto/aen.py:219-227@905b8d2d8]). A fresh process cannot reproduce the run's predictions
  bitwise; X1's own measurement (≤ 6.8e-10) is consistent with this.
- *Merge.* Key-wise float addition is commutative but not associative. (r1+r2)+r3 and r1+(r2+r3) differ in 869 /
  857 entries of b, and in 113,675 entries of `hat` A. A "state-based CRDT" requires an associative, commutative,
  idempotent join, and float addition is neither associative nor idempotent. Duplicate delivery double-counts:
  relative change up to 209× on small entries, as X1 itself warns.
- *Batching.* Predictions and view coordinates were bitwise batch-invariant in all 1,000 single-versus-batch
  comparisons, for both bases. This supports X1.
- **Constructive fix, verified.** Use (i) a canonical key order, (ii) exactly rounded accumulation (`math.fsum` per
  entry), (iii) a cold deterministic solve, and (iv) dot products summed in canonical column order for prediction.
  With all four, A, b, w and predictions are **bitwise identical** across task orders for both bases (0 differences in
  A, b, w and in 2,000 predictions). Without (iv), 1,490 / 2,612 of 4,000 predictions still differ in the last bit
  (≤ 1.8e-15).
- *Cost and remaining gap.* fsum accumulation took 10 s (tile) and 151 s (hat, Python-level) against seconds natively.
  An exactly rounded sum is order-invariant but cannot be un-added. For bitwise retraction and merge, use a
  fixed-point integer accumulator over a declared quantisation of φ and y, which is an exact commutative group.
- *Required rewording.* G2/G3/Prop 6 should read "in exact arithmetic; in IEEE float64 to within the solver tolerance
  plus O(n·ε) accumulation error, and bitwise only under (i)–(iv) on a fixed binary, BLAS and thread count".

**O2. Theorem 1 is correct, but the prose around it is broader than the theorem, and three readings fail.**
[THM-ours, R2-NUM; EMP-ours, R2-NUM: `R2-NUM_on_X1_theorem_scope`]
- *What is proved.* For real non-negative weights over the *whole* universe 𝒟: a state S(D) = Σ w s(d) determines
  L_D mod constants for all D iff dim F ≤ m. The (⇒) proof's split c = c⁺ − c⁻ is valid, and so is the pole argument
  of Cor 2. "For every future dataset" is redundant: take E = ∅.
- **(a) F7 is false as stated.** "Non-quadratic losses ... have no finite additive statistic (Theorem 1)" contradicts
  Theorem 1, which only needs a finite loss span. Two counterexamples, both checked:
  - The Gaussian linear model with *unknown noise variance*, ℓ = ½ log v + (y − wᵀφ)²/(2v). This is not quadratic in
    θ = (w, v), yet (A, b, Σy², n) reproduces the objective to 1.1e-15 relative over 400 θ and its BFGS minimiser to
    2.7e-8.
  - The quartic loss (y − wᵀφ)⁴, reproduced from moment tensors up to order 4 (35 numbers for p = 3) to 5.2e-15.
  - Every exponential-family likelihood without covariates also has a finite span. The Bayesian linear mechanism with
    unknown noise asked for in DIRECTIVE Part 5 §14 is therefore exactly additive; X1's text would have excluded it.
- **(b) The "iff" concerns the objective, not the joint solution.** The cosh(xθ) − 1 losses are linearly independent,
  so their span is infinite. Yet every non-negatively weighted dataset has minimiser 0 (|argmin| ≤ 9e-6 over 200
  random datasets). A 0-dimensional state reproduces joint ERM for every future dataset. §1 Q2 says "beyond that class,
  additivity costs either the raw data or accuracy"; that claim is only proved for objective-exactness. (For squared
  loss with a full-rank feature map, the two notions coincide; I checked this mathematically, not numerically.)
- **(c) Cor 2 is an exact-arithmetic, infinite-universe statement.**
  - On a finite input alphabet (discrete CAM states, quantised inputs, Crucible grid cells), any model has an exact
    additive state: per-input weighted count and target sum, 2K + 1 numbers. A 49-parameter tanh MLP over a 12-letter
    alphabet is reproduced to 4.3e-16 for every future dataset on that alphabet.
  - On a bounded parameter region, the tanh unit's losses have small numerical rank: ε-rank 31 at 1e-12 and 21 at
    1e-8, saturating in the number of data points.
  - Built from 24 pivot points plus a constant, a 25-number additive state reproduces the joint objective of fresh
    datasets at fresh θ to 4.5e-9 relative.
  - Logistic loss has growing ε-rank (262 at 1e-12 for 640 points). Its polynomial approximate sufficient statistics
    (the PASS-GLM idea: Huggins, Adams, Broderick, NIPS 2017, arXiv 1709.09216; fetched, [PR] per the arXiv comments
    field) converge, but slowly: degree 12, 455 numbers, minimiser error 0.008. They must be constrained to the
    validity region, otherwise the minimiser escapes to |w| ~ 1e4–1e14.
  - The obstruction for deep networks is therefore the growth of the ε-rank of the loss family with parameter
    dimension. It is not "nonlinearity" or "trainable hidden units" as such. X1's sentence "Cause 3 cannot be removed
    with any bounded additive state" is true only with the words "exactly, in exact arithmetic, over a continuum of
    inputs".
- **(d) The theorem covers (ℝ^m, +) states only.** Other commutative monoids are bounded, mergeable and
  order-invariant, and are not covered: max/min, OR, or a top-k semilattice. X1's own registry is an OR-semilattice
  state (the bit "key ever seen"), and that bit is exactly what makes Prop 2 usable without the data. The summary's
  "commutative monoid ⇒ order-invariant" is fine, but Theorem 1 says nothing about such states.

**O3. G1 ("exact equality with joint ridge") is a CG-tolerance statement, and its accuracy degrades with κ, which grows
linearly with the stream.** [EMP-ours, R2-NUM: `R2-NUM_on_X1_solver`; CODE]
- *Conditioning.* A is singular: each tiling-level's cells sum to the bias feature. The check confirms a null vector,
  |Av|/|v| = 0. Hence λ_min(A + λI) = λ exactly and κ = (λ_max(A) + λ)/λ. λ_max(A) grows linearly with n, because
  the bias is always on.
- *Accuracy.* A relative residual of 1e-12 bounds the forward error only by κ·1e-12. Measured against a long-double
  iterative-refinement reference, at the same rtol (AEN0_L tile, 4 levels × 4 tilings, Exp1b stream seed 0,
  cold PCG, rtol 1e-12):

  | t (samples) | D | λ | κ(A+λI) | PCG iters | s / solve | true rel. residual | weight fwd. error | max pred. error (scale ≈ 3) |
  |---|---|---|---|---|---|---|---|---|
  | 10 (2,000) | 9,941 | 1 | 3.1e3 | 447 | 0.4 | 8.7e-13 | 8.8e-11 | 1.7e-10 |
  | 10 | 9,941 | 1e-2 | 3.1e5 | 2,628 | 2.5 | 8.3e-13 | 4.8e-9 | 9.9e-9 |
  | 10 | 9,941 | 1e-4 | 3.1e7 | 4,513 | 5.9 | 7.9e-13 | 5.6e-7 | **8.9e-7** |
  | 100 (20,000) | 54,440 | 1 | 2.8e4 | 751 | 4.0 | 9.5e-13 | 8.5e-11 | 1.1e-10 |
  | 100 | 54,440 | 1e-2 | 2.8e6 | 6,415 | 48 | 9.6e-13 | 3.5e-9 | 5.4e-9 |
  | 100 | 54,440 | 1e-4 | 2.8e8 | **20,000 = maxiter** (`info = 20000`) | 140 | **2.2e-8** | n/c | **6.5e-3** vs a partially refined solution (see below) |

  - The first five solves reported `info = 0` and met the 1e-12 residual. At X1's λ = 1 the error stays ≈ 1e-10,
    consistent with X1's ≤ 7.6e-10 [EMP-ours, X1]. At the same rtol, λ = 1e-2 costs two orders of magnitude and
    λ = 1e-4 four.
  - **Silent non-convergence.** At t = 100 and λ = 1e-4 the PCG hit X1's `maxiter = 20000` with relative residual
    2.2e-8. X1's `solve()` would have stored and used this result without a warning. Starting from it, four refinement
    rounds (≤ 8,000 PCG iterations each, residual down to 2.8e-9) moved the predictions by up to 6.5e-3 at scale 3.2.
    Each round is a CG correction and cannot increase the M-norm error, so X1's returned solution is at least half
    that M-norm distance from the exact one. Its exact prediction error is not certified here (the reference did not
    fully converge either).
    "Relative residual ≤ 1e-12" is therefore not a certificate of 1e-10 agreement.
  - λ_max(A) ≈ 1.4·n here, so for fixed λ, κ grows linearly with the stream. The cost of a cold solve grew 12× (λ = 1)
    to 19× (λ = 1e-2) from 2,000 to 20,000 samples.
  - The reference converged to a long-double relative residual of ~2e-17 in the first five rows.
  - The t = 200 checkpoint was not run: I stopped the check after row 6 to stay within its CPU budget (6.5 CPU-min).
- *Silent failure.* `AEN.solve` records `info` but never checks it, and `predict` uses whatever CG returned
  [CODE proposals/X1/proto/aen.py:161-166@905b8d2d8]. This was demonstrated above: `info = 20000`, residual 2.2e-8
  where 1e-12 was requested. A non-converged or indefinite solve (O5) is consumed silently.
- *Reference independence.* The "independent batch path" (LSQR on the design matrix) shares X1's feature code and
  stops on its own tolerance (`istop = 2`). It validates accumulation and solve, not the feature map.

**O4. "Exact pruning" (Prop 4) is not composable with lazy materialisation (Prop 2) unless pruned keys are
tombstoned.** [EMP-ours, R2-NUM: `R2-NUM_on_X1_lazy_prune_admit` b]
- *Mechanism.* Pruning erases the registry's "never seen" certificate. When a pruned key re-activates, it is
  re-materialised as new, with zero history, so Prop 2's premise is false.
- *Measured.* Tile family, 2 levels × 2 tilings. Pruning the finest level after 50 tasks and streaming 50 more:
  489 of 610 pruned features came back. A then differs from the Gram matrix of the log by up to 349. Predictions differ
  from joint ridge on the resulting ledger by up to **1.68** (rms 0.21, prediction scale 3.97).
- *Fix.* With tombstones (pruned keys are never re-materialised), predictions equal joint ridge on the pruned ledger
  to 1.4e-11.
- Pruning is [PLANNED] in X1, so this is a design requirement, not a bug in run code. It applies equally to
  "archive rather than delete".

**O5. Inexact admission makes the evidence indefinite, and CG does not notice.**
[EMP-ours, R2-NUM: `R2-NUM_on_X1_lazy_prune_admit` c]
- `log` admission of a random 2-D view family after 100 tasks: λ_min(A) = −1.9e-13 (rounding), PSD.
- `res` admission (2,000-sample reservoir of 20,000): λ_min(A) = −175.5, 60 eigenvalues below −1e-8, and A + λI is
  **not** positive definite.
- `zero`, then a later exact `log` admission: λ_min = −3,043, 36 negative eigenvalues.
- In both inexact cases X1's PCG returned `info = 0` with relative residual ≤ 2e-12, after 4,278 / 2,470 iterations.
  The "ridge solution" it returned is the stationary point of an indefinite quadratic: a saddle, not a minimiser.
- This sharpens X1's F5 / §6.2 ("the evidence no longer corresponds to any dataset"): the failure has a cheap,
  deterministic detector. Attempt a Cholesky / LDLᵀ inertia check, or a Lanczos λ_min estimate, inside the
  transaction, before the statistical validation gate.

**O6. The restart guarantee depends on regenerating random offsets from a seed, without a content hash.** [CODE; NEP 19]
- `TilingFamily` persists the seed and regenerates `offsets` with `default_rng(seed).uniform(...)`
  [CODE proposals/X1/proto/aen.py:36-38,47-54@905b8d2d8].
- NumPy's NEP 19 (fetched) guarantees stream compatibility only for the BitGenerators' `bytes`, `integers` and
  `random`. `Generator` distribution methods may change between X.Y releases, and NumPy recommends pinning the version
  for exact reproduction.
- After such a change, every cell key would silently refer to a different cell while the stored evidence keeps the old
  keys. Predictions would be wrong, with no error raised.
- H1 hashes its regenerated maps and refuses to load on mismatch [CODE src/clr/analytic.py:72-89]. X1 should persist
  the offsets (r·L·levels floats) or hash them.

**O7. Persistent-memory accounting.**
- "Persistent floats" counts nnz_upper(A) + 2D [CODE aen.py:212-217]. It excludes the registry, which X1 itself
  counts as 1.48 M ints next to 1.15 M evidence floats (exp1 seed 0, AEN0_L).
- It also excludes the CSR index arrays.
- Exact growth needs the log as well. Exact-growth AEN therefore stores log + evidence + registry, which is strictly
  more than the log. This belongs mainly to R2-CAP's lens; I flag it because "evidence is a compressed exact state" is
  the numerical premise of the design.

**O8. Prop 5 is proven for `tile` only, and the recommended `hat` basis exceeds the tile formula.**
- A hat corner's support spans 2 cells per axis. It overlaps up to 3^r corners of the same tiling-level, and up to 3^r
  of each coarser level when widths halve. A per-family bound for L = 1 is therefore
  nnz_upper ≤ D(levels·3^r + 2) [THM-ours, R2-NUM, elementary].
- Measured nnz_upper/D for AEN0_hat (seed 0) is 87. That is above the tile formula's 50 (L = 1, 3 levels, r = 4) and
  below 245. This is not a violated claim, but the basis X1 now recommends has no stated bound.

**O9. Retraction "by subtraction" is algebraically exact, not bitwise.** [EMP-ours, R2-NUM: lazy_prune_admit d]
- Subtracting task 37's contribution, compared with never adding it:
  - tile: A identical; b differs in 31 entries (≤ 2.3e-13); weights differ in 765 of 789 entries (≤ 1.2e-14);
  - hat: A differs in 22,003 entries.
- Features active only in the retracted task return to exactly 0 in A and b (single-task sums cancel exactly). That
  is a pleasant property, and it supports X1.
- Directive Part 5 §14 asks for exactly this distinction. Bitwise retraction needs the integer accumulator of O1.

## 3. Counterexamples and executable checks

All checks: `taskset -c 48`, 1 BLAS thread, X1's code imported read-only. Run commands are in each script's
docstring; outputs are `.json` and `.out` next to the script. "CE" means a counterexample to the claim as worded;
"supports" means the check came out in X1's favour.

| guarantee / claim | assumption that can fail | check (`reviews/R2/checks/`) | result | verdict |
|---|---|---|---|---|
| F7 "non-quadratic losses have no finite additive statistic" | loss span infinite | `R2-NUM_on_X1_theorem_scope` A1, A2 | unknown-variance Gaussian NLL exact to 1.1e-15; quartic loss exact to 5.2e-15 | **CE** (Theorem 1 itself is fine) |
| Thm 1 "iff" read as "reproduces joint training" | objective vs minimiser | same, D | infinite-span cosh losses, minimiser always 0 (≤ 9e-6): 0-dim state is ERM-exact | **CE** to the broad reading |
| Cor 2 "trainable hidden units ⇒ no finite exact additive state" | infinite input universe; exact arithmetic | same, E, F, B | finite alphabet: exact 25-number state for a 49-parameter tanh MLP (4.3e-16); bounded θ: 25-number ε-state, 4.5e-9 | **CE** outside its exact-arithmetic, continuum scope |
| Thm 1 (squared, quartic spans) | — | same, B | numerical ranks 9 and 34 equal the theoretical span dimensions; logistic rank keeps growing | **supports** |
| approximate sufficiency for logistic loss | — | same, C | Chebyshev degree 2→12 (10→455 numbers): objective error 0.76→0.007, constrained minimiser error 0.41→0.008; unconstrained minimiser escapes | scope point (slow; region-bound) |
| G2 order invariance (bitwise) | float non-associativity | `R2-NUM_on_X1_float_order` | tile A bitwise invariant; b: 1,646 / 2,543 entries differ; hat A: 222,135 entries differ | **CE** (tolerance only) |
| G2 merge / CRDT | associativity, idempotence | same | 857–934 b entries and 113,675 hat-A entries differ between merge trees | **CE** |
| G3 restart (bitwise) | w persisted; cold vs warm | same | warm vs cold weights differ by ≤ 1.3e-10 / 8.0e-10; prototype does not persist w | **CE** (tolerance only) |
| batch invariance of predictions | gemm/gemv summation order | same | 0 / 1,000 differences (both bases) | **supports** |
| bitwise order invariance is achievable | — | same, fix | canonical order + fsum + cold solve + canonical dot order: A, b, w and predictions bitwise identical | **supports a repaired G2/G3** |
| Prop 2 lazy materialisation | — | `R2-NUM_on_X1_lazy_prune_admit` a | tile: incremental A = batch Gram bitwise; hat: last bits; predictions vs dense batch ridge ≤ 2.9e-11 / 1.8e-10 | **supports** |
| Prop 4 exact pruning, composed with Prop 2 | registry certificate survives pruning | same, b | pruned keys re-materialised with zero history: predictions off by up to 1.68 vs joint ridge; tombstones fix it (1.4e-11) | **CE** without tombstones |
| F5 inexact admission "no longer corresponds to any dataset" | PSD of the evidence | same, c | res: λ_min(A) = −175.5; zero→log: −3,043; CG reports success both times | **supports F5, sharpened** (indefinite; undetected by CG) |
| "removal by subtraction is exact" | float cancellation | same, d | tile b: 31 entries differ; hat A: 22,003 entries; weights differ in almost every entry (≤ 1.6e-12) | **CE** (tolerance only); single-task features return exactly to 0 |
| G1 exact equality with joint ridge | κ·rtol small | `R2-NUM_on_X1_solver` | λ = 1: ≈ 1e-10 (supports X1's numbers); λ = 1e-2: 5e-9 to 1e-8; λ = 1e-4: 8.9e-7 with rel. residual ≤ 1e-12 and `info = 0`; at n = 20,000, λ = 1e-4: maxiter hit, residual 2.2e-8, silently used | **supports at X1's λ; CE to "exact" in general** (error ∝ κ ∝ n/λ; silent non-convergence) |
| F6 float accumulation | n·ε small | same | b naive vs exactly rounded ≤ 2.9e-13 relative at t = 10, ≤ 7.4e-14 at t = 100 (tile A exact) | **supports** float64 at this scale |

## 4. Most decisive discriminating experiment (pre-registrable)

**E-NUM-X1: "exact evidence at scale, with integrity audits".** One stream, five learners, decided by
DIRECTIVE Part 5 §11 C (old-task generalisation) and §11 B (numerical drift), with integrity gates.

- **Stream.** ≥ 10⁶ samples and ≥ 10⁴ task shifts with recurrence, d ≥ 32 with a 2–4-dimensional relevant subspace
  (X1's Exp2 generator scaled up, or the BENCH team's E-B equivalent). One mechanism change on half the input space
  at 60 % of the stream; old-regime recurrence at 80 %. Five stream seeds. Hyper-parameters on a separate dev seed only.
- **Learners, matched on total persistent bytes.** "Persistent" counts registry, index arrays, log, reservoir and
  optimiser state.
  1. AEN: `hat` basis, `log`-mode growth, tombstoned pruning, all fixes of O1.
  2. Analytic random-feature ridge: dense Cholesky, D chosen to match the bytes.
  3. MLP + reservoir replay.
  4. H1 arrowhead (routed blocks + global block).
  5. The best X2/X3 configuration available at that time.
- **Integrity gates (AEN fails the experiment if any gate fails), at 20 checkpoints.**
  - G-a: max |pred_AEN − pred_ref| ≤ 1e-9 × prediction scale. pred_ref is a long-double iterative-refinement solve of
    the batch Gram rebuilt from the log on the current ledger.
  - G-b: bitwise-identical predictions on 10⁴ probes across 2 task orders × 2 fresh processes (same binary and thread
    count).
  - G-c: every solve reports convergence, and λ_min(A_ledger) ≥ −1e-10·‖A‖ (Lanczos).
  - G-d: every pruned key stays tombstoned.
- **Primary outcome** (pre-registered, one-sided, 95 % CI over seeds by paired t). AEN *wins* if both hold:
  - worst-task forgetting F_worst (§11 C, on fresh instances) is lower than both RF ridge and MLP + replay;
  - final mean error is ≤ 1.10 × MLP + replay's.
  AEN *loses* if F_worst is not lower than RF ridge's (then the ledger buys nothing over a fixed dense basis), or if
  its mean error is > 1.25 × MLP + replay's.
- **Secondary outcomes.**
  - Current-regime and recurring-old-regime accuracy separately (§11 F).
  - Bytes per retained task.
  - Solve seconds per update at 10⁶ samples. AEN loses on practicality if it exceeds 10× the dense Cholesky of
    learner 2.
- **Why this decides.** The test asks whether the extra machinery (ledger, registry, log) buys *uniform retention*
  beyond what exactness on a fixed dense basis already gives. That is the only advantage X1 itself claims after its
  own runs (§8). The gates check that "exact" still means something numerically at the scale where it would be used.

## 5. What is genuinely complementary / worth adopting

I authored no proposal, so I list what any synthesis (VCEN, Part 5 §12) should adopt from X1, with the numerical
repairs.
1. **Evidence as state, weights as a materialised view.** Keep (A, b, n, Σy²) and treat w as a cache. Persist w too,
   whenever protected outputs must be bitwise.
2. **The content-addressed lazy registry as a certificate of silence.** It is what makes zero-padding provably exact
   (Prop 2; confirmed bitwise for `tile`). Pair it with tombstones (O4).
3. **Transactional admission with bit-identical rollback,** plus a deterministic definiteness gate (Cholesky or Lanczos
   λ_min) before the statistical validation gate (O5).
4. **Recording the true residual** after every iterative solve, as `aen.py` already does. Also *act on* `info` and on
   the residual, and report κ.
5. **Exact, mergeable accumulation.** Integer fixed-point accumulators over a declared quantisation give bitwise order
   invariance, associative merge and bitwise retraction. Exactly rounded summation (fsum) gives order invariance only.
   Canonical key order and canonical dot-product order give bitwise solves and predictions (O1).
6. **The "squared loss over a fixed basis" restriction is broader than X1 says.** Any loss with a finite-dimensional
   span qualifies, e.g. unknown noise variance (Bayesian linear mechanisms). Analytic losses on a bounded parameter
   region admit ε-approximate additive states with an explicit error budget. Use this for calibrated uncertainty
   (Part 5 §14 `predict_uncertainty`).
7. **Prop 3 as an admission rule.** Admit a family exactly only with backfill or a silence certificate. Otherwise
   record the admission as approximate, together with its measured error.

## 6. The 17 questions of DIRECTIVE Part 5 §10

1. **What exactly is preserved?** Not any prediction. What is preserved is every past sample's contribution to
   (A, b, n, Σy²), the immutable families and the registry. Predictions on old tasks equal joint ridge on all data
   with the current ledger, to CG tolerance ([THM-ours, X1] G1; tolerance measured here, O3). Bitwise preservation
   holds only for the evidence entries that are integer counts (`tile` A).
2. **What may change?** w (recomputed on every solve). The ledger grows (lazy features; families by transaction).
   Old predictions move whenever joint ridge moves them: capacity competition (Exp2: max forgetting 0.83 with random
   views [EMP-ours, X1]). In `res`/`zero` modes the evidence stops being any dataset's Gram matrix and can become
   indefinite (O5).
3. **Which guarantees are mathematical?** Thm 1, Cor 1, Cor 2 (exact arithmetic, continuum of inputs), Props 1–5 and
   the order invariance of the multiset statistic, all [THM-ours, X1], checked here. Restrictions: O2 (scope), O4
   (pruning composed with the lazy registry), O8 (hat bound).
4. **Which are numerical approximations?** G1 (CG rtol 1e-12; error ∝ κ, O3); G2/G3/merge/retraction (tolerance,
   not bitwise, O1/O9); `res`/`zero` admission (approximate, can be indefinite); AEN-1 discovery (float32 SGD).
5. **Which claims rely on privileged routing?** None for AEN-0: content addressing uses no task identity.
   - AEN-1 uses task boundaries for its consolidation schedule (every 10 tasks) and for the 10 % per-task validation
     split. That is boundary information, not identity.
   - The oracle-view AEN uses U* and is labelled as a reference.
   - Exp3's local re-weighting uses the evidence only.
6. **Unseen examples?** In visited cells the basis interpolates (hat) or is piecewise constant (tile). In unvisited
   fine cells, unmaterialised features have weight 0, so predictions fall back to coarser levels and the bias.
   Generalisation is decided by the basis and views (F1/F10), not by exactness. Numerically, unseen-cell predictions
   are exact consequences of the ledger.
7. **Contradictory evidence?** Commutative evidence averages regimes by count (Exp3: changed-half MSE 0.85
   [EMP-ours, X1]). Exact retraction by subtraction is algebraic, not bitwise (O9). Every recency remedy leaves the
   exact class (X1 F2).
8. **Mechanism changes and later returns?** Averaging over eras; nothing versions regimes. A returning regime
   inherits the average. Global decay forgets the unchanged half; local re-weighting is order-dependent and makes
   false revisions (Exp3).
9. **Representations saturate?** A fixed ledger saturates in capacity (exact capacity competition, Exp2). The ledger
   can always grow, but κ grows with n (O3). Lazily added fine features have tiny counts, so their weights are
   λ-dominated (G5 inertia).
10. **Noisy observations?** Ridge is the correct estimator for Gaussian noise. Heavy tails are not covered: Huber or
    absolute loss have infinite span (Thm 1). Noise does not affect exactness, but it does affect the change-test false
    positives (Exp3: +23 % false revisions).
11. **1,000–10,000 shifts?** Measured to 1,000 shifts and 2·10⁵ samples [EMP-ours, X1 Exp1b]:
    - D ×2.37, no saturation;
    - evidence 3.6× the raw log;
    - PCG iterations 438 → 1,262 at λ = 1.
    - Conditioning: λ_max(A) ≥ A_bias,bias = n, and measured λ_max ≈ 1.4·n (O3). So κ ≈ 1.4·n/λ: about 3·10⁵ at
      2·10⁵ samples and λ = 1, and about 3·10⁶ at 2·10⁶. At the same rtol, prediction error grows roughly ∝ κ (O3).
    - 10⁴ shifts: not run.
12. **Shared representations need to change?** They cannot change in place: features are immutable. Change means
    appending a family (exact only with the log, Prop 3). Upstream encoder drift invalidates the ledger (F9).
13. **Real persistent memory complexity.**
    - Evidence: nnz(A) + 2D floats.
    - Registry: ~(3 + r) ints per feature (1.48 M ints for 1.15 M floats in Exp1).
    - CSR indices.
    - Offsets/seeds.
    - The log (needed for exact growth), plus reservoirs.
    - In Exp1b the evidence alone is 3.6× the log at 1,000 shifts. In Exp2 AEN-1's evidence is 7.9 M floats against a
      0.59 M log [EMP-ours, X1].
14. **Active computation complexity.**
    - observe: O(a²) per sample.
    - solve: O(iters × nnz(A)) after any update, with iters growing like √κ_eff. Measured 0.4–6 s per solve at
      D ≈ 10⁴–5·10⁴, up to 48 s at λ = 1e-2 and D = 54,440.
    - predict: O(a) per query.
    - admission: O(N·a·a_new) over the log.
15. **Can it outperform simple replay?** Not on mean accuracy in X1's own runs: MLP + replay won both regression
    benchmarks. It does win on worst-task error and forgetting in Exp1 (hat basis) [EMP-ours, X1].
16. **Can it generalise to novel combinations?** Only additively over views. Interactions need joint views (curse of
    dimensionality in the view dimension r, F1). Not tested.
17. **Does it truly learn neural parameters?** Partly. The persistent learned object is second-order statistics plus
    a linear readout over fixed (tile/hat) or once-learned-then-frozen (AGOP view) features. Nothing nonlinear is
    updated after admission. It is a growing-basis linear model, "neural" in the cascade-correlation sense only.

## 7. Proposed KB entries

For `kb/claims.md`:
- [C-R2NUM-1] X1 Theorem 1 is correct for objective-exactness: real non-negative weights, the whole data universe, s
  unrestricted. "For every future dataset" is implied by the case E = ∅. X1 F7 ("non-quadratic losses have no finite
  additive statistic") contradicts it: the Gaussian linear model with unknown noise variance (state A, b, Σy², n) and
  the quartic loss (moment tensors) are exactly additive (1.1e-15 / 5.2e-15) — [THM-ours] reviews/R2/R2-NUM_on_X1.md
  O2; [EMP-ours] reviews/R2/checks/R2-NUM_on_X1_theorem_scope.json A1, A2
- [C-R2NUM-2] Objective-exactness is strictly stronger than reproducing the joint ERM solution: cosh(xθ) − 1 losses
  have infinite span, yet every weighted dataset's minimiser is 0 (a 0-dim state is ERM-exact) — [THM-ours]
  R2-NUM_on_X1.md O2(b); [EMP-ours] R2-NUM_on_X1_theorem_scope.json D
- [C-R2NUM-3] X1 Cor 2 (trainable hidden units ⇒ no finite exact additive state) needs exact arithmetic and a
  continuum of inputs. A 49-parameter tanh MLP over a 12-letter input alphabet has an exact 25-number additive state
  (4.3e-16). A tanh unit over a bounded parameter region has a 25-number ε-additive state reproducing joint objectives
  of fresh datasets to 4.5e-9 — [EMP-ours] R2-NUM_on_X1_theorem_scope.json E, F
- [C-R2NUM-4] AEN in float64: under a task permutation, tile A (integer counts) is bitwise invariant but b differs in
  1,646 / 10,682 entries; hat A differs in 222,135 / 1,114,881. Merge is not associative. Cold vs warm solves differ by
  ≤ 8e-10. The weights differ in every entry. With canonical key order + exactly rounded accumulation + cold solve +
  canonical dot order, A, b, w and predictions become bitwise identical across orders (both bases, 1 thread) —
  [EMP-ours] reviews/R2/checks/R2-NUM_on_X1_float_order.json
- [C-R2NUM-5] Exact pruning (X1 Prop 4) composed with lazy materialisation (Prop 2) is inexact unless pruned keys are
  tombstoned. Without tombstones, 489 / 610 pruned keys were re-materialised with zero history and predictions
  deviated from joint ridge on the resulting ledger by up to 1.68 (scale 3.97); with tombstones, ≤ 1.4e-11 —
  [EMP-ours] R2-NUM_on_X1_lazy_prune_admit.json b
- [C-R2NUM-6] Reservoir (`res`) and `zero`-then-`log` admission make AEN's evidence indefinite (λ_min(A) = −175.5 and
  −3,043; A + λI not PD), while Jacobi-PCG still reports info = 0 and relative residual ≤ 2e-12 — [EMP-ours]
  R2-NUM_on_X1_lazy_prune_admit.json c
- [C-R2NUM-7] AEN's joint-ridge equality is a CG-tolerance equality. With rtol 1e-12 the prediction error vs a
  long-double-refined reference scales with κ(A + λI) = (λ_max(A) + λ)/λ, where λ_max ≈ 1.4·n (A is singular, so
  λ_min = λ): ≈ 1e-10 at λ = 1 (X1's setting), 5e-9 to 1e-8 at λ = 1e-2, 8.9e-7 at λ = 1e-4, with "converged" solves.
  At 20,000 samples and λ = 1e-4 the PCG hit maxiter (residual 2.2e-8 instead of 1e-12), and `AEN.solve` uses the
  result without checking `info`. Solve time grew 12–19× from 2,000 to 20,000 samples — [EMP-ours] R2-NUM_on_X1_solver.json
- [C-R2NUM-8] Retraction by subtraction in AEN is algebraically exact but not bitwise: tile b 31 entries differ, hat A
  22,003, and weights differ in almost every entry (≤ 1.6e-12). Features active only in the retracted task return
  exactly to 0 — [EMP-ours] R2-NUM_on_X1_lazy_prune_admit.json d

For `kb/open_questions.md`:
- [Q-R2NUM-1] Can exact integer (fixed-point) accumulators for the evidence (A, b) be made cheap enough at CAM scale,
  and which quantisation of features and targets keeps them meaningful? They give bitwise order invariance,
  associative merge and bitwise retraction (R2-NUM_on_X1.md O1, O9)
- [Q-R2NUM-2] How does the ε-rank of the loss family of a small trainable network over a bounded parameter region
  grow with parameter dimension? Where does approximate additive sufficiency become more expensive than the raw log?
  (R2-NUM_on_X1.md O2(c))

For `kb/disagreements.md`:
- [D-R2NUM-1] X1: "cause 3 (moving hidden units) cannot be removed with any bounded additive state" vs R2-NUM: "true
  only in exact arithmetic over a continuum of inputs; on finite alphabets exact bounded states exist, and on bounded
  parameter regions ε-exact ones do; the operative obstruction is ε-rank growth with parameter dimension" — open
- [D-R2NUM-2] X1 G2/G3: "order-invariant, mergeable (CRDT), restart-safe" vs R2-NUM: "only to tolerance in IEEE
  float64 (float addition is not associative; w is not persisted; warm-start path dependence); bitwise only with
  canonical order, exact accumulation and persisted or cold-solved w" — open (resolvable by rewording + the O1 fixes)
