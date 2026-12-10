# RD theory: when can sufficient statistics follow a changing representation?

Team RD, DNI workstream, 2026-12-10. Discovery-mode theory. Tags: [THM-ours] proved here, [THM-lab] proved earlier in
this lab (theory/ICL/ICL_EXTENSIONS.md Q5, theory/FORGETTING_THEORY.md §7), [THM-src] from a cited paper.
Numerical checks: `test_rdlib.py` (tier 0) and the E1/E2 runs (`run_e1.py`, records in `dni/lab/LOG.jsonl`).

## 0. Setting and what the lab already proved

Head y ≈ Wᵀz, z = φ(x). The learner's persistent state is the statistic of a *tracked* map τ: X → ℝ^m that contains a
constant coordinate (bias):

  S_τ = Σ_i w_i τ(x_i)τ(x_i)ᵀ,  B_τ = Σ_i w_i τ(x_i)y_iᵀ,  n = Σ_i w_i   (weights w_i ≥ 0; unit weights = ordinary data).

The head is W = (S + Λ)⁻¹B with a prior precision Λ (ridge: Λ = λP, P = diag(0, 1, …, 1)).

Already established, not repeated here:
* Q5.2 / Thm 7.3 [THM-lab]: if *arbitrary* future features are allowed, exact backfill needs the multiset of past inputs.
* Q5.3 / Thm 7.2 [THM-lab]: zero-padding equals joint training iff the new features vanish on the history. Otherwise it
  is exact for a counterfactual history and can damage old predictions (Thm 7.1).
* Q5.4 [THM-lab]: a known invertible linear map migrates (S, B) exactly. Ridge predictions are not invariant, because
  the prior is not migrated (fixed in §5).
* Thm 7.5 [THM-lab]: a pre-declared tracked reservoir ψ gives exact statistics for every z = Mψ.

What was missing, and is answered below:
1. An *if-and-only-if* characterisation of exact transport, including nonlinear invertible maps (§1).
2. What feature learning *means* inside the exact class (§2).
3. Which part of the data exact backfill really needs (§3).
4. What is irretrievably lost under approximate transport, and the best archive-free substitute (§4).
5. The prior-transport fix (§5).
6. Why low-rank sketches compress the wrong axis (§6).

## 1. Theorem RD-1 (exact transport ⇔ linearity in the tracked coordinates on the data support)

Let M ⊆ X be the set of inputs a history may contain (the data support / manifold). Let φ′: X → ℝ^d be a new
representation. Say φ′ is **exactly transportable from τ on M** if there are maps F_B, F_C, F_S with

  Σ w_i φ′(x_i)y_iᵀ = F_B(S_τ, B_τ, n),  Σ w_i φ′(x_i)τ(x_i)ᵀ = F_C(S_τ, B_τ, n),  Σ w_i φ′φ′ᵀ = F_S(S_τ, B_τ, n),

for every finite weighted history on M with arbitrary real targets y_i ∈ ℝ^k.

**(a) Target block.** F_B exists iff there is a matrix T (d × m) with φ′(x) = Tτ(x) for all x ∈ M.

*Proof.*
* (⇐) Σ w φ′yᵀ = T B_τ.
* (⇒)
  1. Fix any finite set x_1, …, x_N ∈ M with unit weights.
  2. Two histories on these same inputs, with targets Y and Y′, have identical S_τ and n.
  3. If also Σ τ_i(y_i − y′_i)ᵀ = 0, then F_B forces Σ φ′_i(y_i − y′_i)ᵀ = 0.
  4. With k = 1 and δ = y − y′ arbitrary in ℝ^N: ker 𝒯 ⊆ ker Φ′, where 𝒯 = [τ_1 … τ_N] and Φ′ = [φ′_1 … φ′_N].
  5. Hence the row space of Φ′ lies in the row space of 𝒯, i.e. Φ′ = T_N 𝒯.
  6. Pick N_0 points whose τ-images span span τ(M), which has dimension ≤ m. T is then fixed on span τ(M).
  7. Adding any further x ∈ M to that set gives φ′(x) = Tτ(x) with the same T. ∎

**(b) Then the other blocks follow:**

  F_C = T S_τ,  F_S = T S_τ Tᵀ.

*Proof.* Substitute φ′ = Tτ. ∎

**(c) Gram block alone** (unlabelled statistics, or histories with zero targets). F_S exists iff
φ′(x)φ′(x)ᵀ = 𝓛(τ(x)τ(x)ᵀ) on M for one fixed linear map 𝓛.

*Proof.* The same kernel argument, with real weights in place of targets: Σ w_i τ_iτ_iᵀ = Σ w′_i τ_iτ_iᵀ implies
Σ w_i φ′_iφ′_iᵀ = Σ w′_i φ′_iφ′_iᵀ. ∎

With a constant coordinate in τ, (c) asks that the entries of φ′φ′ᵀ be quadratic forms in τ on M. That is strictly
weaker than (a): φ′ = |linear form| would pass (c) but fail (a).

**Corollary RD-1.1 (nonlinear invertible maps do not transport).**
* Suppose φ′ = g∘τ with g invertible but not affine on span τ(M). Then no exact transport of (S, B) exists, however
  smooth or invertible g is.
* Counterexample (checked in `test_rdlib.py::test_nonlinear_invertible_map_is_not_transportable`):
  * scalar z, g(z) = z³;
  * history 1: class 0 at {0, 2}, class 1 at {0, 0};
  * history 2: class 0 at {1, 1}, class 1 at {−1, 1};
  * identical n, Σz, Σz² and per-class (count, Σz), yet Σg = 8 vs 2.
* What invertibility *does* buy is **function** transport, not statistic transport. The old head as a function of the
  new coordinates is h_old∘g⁻¹: exact, but nonlinear in z′. A linear head over z′ cannot represent it. The only way to
  keep it is to keep the old computation (an immutable pathway or adapter).
* So "transport through an invertible nonlinear change" reduces to *immutability*, not to a statistic update.

**Corollary RD-1.2 (support identities enlarge the class; a construction).**
* Exactness is required only *on M*. If τ(M) satisfies polynomial identities, maps that are nonlinear in ℝ^m can be
  linear on M:
  * one-hot / partition codes (τ_aτ_b = δ_ab τ_a): every function constant on the cells is linear in τ;
  * unit-norm codes (Σ τ_a² = 1): constants become quadratic forms.
* This is the exact mechanism behind the lab's sparse-tile evidence (X1).
* The construction: design the tracked code so that the future features one wants lie in its linear span on the support.
* The price is m ≥ the number of distinguishable cells. A code fine enough to support arbitrary features becomes an
  archive (Thm 7.3).

**Corollary RD-1.3 (non-invertible linear maps are fine for statistics).** Compression z′ = Tz (rank(T) < m)
transports S and B exactly by (b). Invertibility matters only for keeping old *predictions* (§5), not for the
statistics.

## 2. Theorem RD-2 (inside the exact archive-free class, feature learning = learning the prior)

* Let the state be the statistic (S_ψ, B_ψ, n) of a pre-declared dictionary ψ ∈ ℝ^D.
* By RD-1, the representations with exact statistics are exactly z = Mψ (on the support), for any M chosen at any time
  from any information.
* The joint ridge head over z is then exact (Thm 7.5).

New here:

**(a) Square invertible M.** Ridge over z equals generalised ridge over ψ with prior precision Λ_ψ = λ(MᵀM)⁻¹.

*Proof.* With f = w_zᵀMψ we have w_ψ = Mᵀw_z, so λ‖w_z‖² = λ w_ψᵀM⁻¹M⁻ᵀw_ψ. ∎

**(b) Rank-k M.** Ridge over z equals generalised ridge over ψ restricted to the row space of M (infinite precision on
its orthogonal complement), with precision λ(MMᵀ)⁻¹ inside it.

**(c) Consequence.**
* For any full-rank M, every archive-free exact learner over ψ has the *same hypothesis class*, span ψ.
* Its asymptotic predictor (n → ∞ per class) does not depend on M.
* A learned representation M changes only the inductive bias, i.e. sample efficiency.
* That is precisely what a few-shot probe on *new* classes measures.
* So the strongest claim an archive-free exact learner can make is "my prior for new classes got better". It cannot
  claim "my hypothesis class grew".

**(d) Learning the prior from the statistics alone.**
* With one-hot targets, B_ψ holds the per-class sums. The within-class scatter is therefore computable from the state:

  Σ_w = (S_ψ,⁰ − Σ_c n_c μ_cμ_cᵀ)/n,

  where S_ψ,⁰ is the non-bias block and n_c, μ_c come from B_ψ's bias row and columns.
* Any M = f(Σ_w, {μ_c}) can be updated without data, independently of order and exactly across a restart. Examples:
  within-class whitening; discriminant subspaces.
* This is the only kind of "representation improvement" that is free of transport error by construction.
* It is tested as E3 (`run_e3.py`).

**Cost.**
* State: D(D+1)/2 + Dk numbers.
* Break-even against storing the raw inputs (p numbers each) at n* ≈ D²/(2p) samples (C-SYNVCEN-1).
* For CIFAR (p = 3,072) and D = 2,048 this is ≈ 680 images per 1 MB of statistic, i.e. the statistic costs as much as
  ~5,500 raw images. Exact statistics are not a memory saving at this scale (see E1's memory-matched replay).

## 3. Theorem RD-3 (what exact backfill really needs: the image of the frozen part)

**(a) Sufficiency.** If every admissible future feature factors through a frozen map h (φ′ = g∘h for arbitrary g),
then the weighted multiset {(h(x_i), y_i, w_i)} is sufficient for exact backfill of every φ′.

*Proof.* Every sum in the joint normal equations is a sum of a function of (h(x_i), y_i). ∎

**(b) Necessity.** If g ranges over indicators of Borel sets of h(X), the state must determine that multiset.

*Proof.* Apply Thm 7.3 [THM-lab] to the inputs h(x). ∎

**(c) Quantised latents.** Let ĥ = Q(h) with ‖h − ĥ‖ ≤ ε, and let g be L-Lipschitz with ‖g‖ ≤ R. Then

  ‖ΔS′‖_F ≤ 2nRLε,  ‖ΔB′‖_F ≤ nLε·max‖y‖,  ‖ΔC‖_F ≤ nLε·max‖τ‖.

*Proof.* Termwise: ‖g(h)g(h)ᵀ − g(ĥ)g(ĥ)ᵀ‖ ≤ 2RLε. ∎

Combined with the perturbation bound for ridge (FORGETTING_THEORY Prop 4.7), this bounds the head error.

**(d) Polynomial upper levels: an N-free exact state.**
* Restrict the future features to polynomials of degree ≤ p in u = Uᵀh(x) ∈ ℝ^k, for a frozen projection U.
* Then the moments of u up to degree 2p, and the label moments up to degree p, are sufficient:

  C(k+2p, 2p) + k_y·C(k+p, p) numbers, independent of the number of samples N.

* Example: k = 32, p = 2 gives 58,905 + 561·k_y numbers.
* This is Thm 7.5 with the monomial dictionary. By RD-2, learning *which* quadratic features to use is then a
  prior inside span{monomials}.

**Reading.** "Hierarchical semantic stability" (DIRECTIVE §8) has an exact formal content:
* A frozen lower level h is precisely what keeps a latent archive valid forever.
* Exact backfill then needs only N·dim(h) numbers (or N·bits after quantisation), not raw data.
* Latent replay and REMIND break this whenever the lower level's normalisation statistics keep adapting, which
  Pellegrini et al. call "aging" of the stored latents.
* Without a frozen lower level, nothing short of the raw data is sufficient.

## 4. Theorem RD-4 (approximate transport: the error, and what is irretrievably lost)

**Setting.**
* A new block g joins at time t₀.
* On the old data write g(x_i) = Tᵀτ(x_i) + e_i, where T is any linear map. In practice T is fitted on current data,
  as in LDC and DPCR.
* The archive-free transports (implemented in `rdlib.Stats.grow`) are:

  * "lin": Ĉ = TᵀS_τ, Ĝ = TᵀS_τT, Ĥ = TᵀB_τ
  * "linN": as "lin", plus n·Σ̂_e on Ĝ, where Σ̂_e is the residual covariance on current data
  * "zero": Ĉ = Ĝ = Ĥ = 0 (Thm 7.2a)

**(a) Exact errors.**

  C − Ĉ = Σ e_iτ_iᵀ
  G − Ĝ = TᵀΣτ_ie_iᵀ + Σ e_iτ_iᵀT + (Σ e_ie_iᵀ − nΣ̂_e)
  H − Ĥ = Σ e_iy_iᵀ

If T were the least-squares map *of the old data*, then Σ eτᵀ = 0, so Ĉ is exact. Ĝ is then wrong only by the
residual-energy mismatch, and the only remaining error is Σ e yᵀ.

**(b) Irretrievability of Σ_old e yᵀ.**
* No function of (S_τ, B_τ, n) and of the new data determines Σ_old e_iy_iᵀ.
* Construction:
  1. Take two old points with the same τ (hence identical S_τ contributions) and different new-feature values,
     g(x_1) ≠ g(x_2).
  2. Swap their labels.
  3. S_τ, B_τ and n are unchanged.
  4. Σ e yᵀ changes by (e_1 − e_2)(y_1 − y_2)ᵀ ≠ 0.
* This term is *exactly the evidence that the new features carry about the old labels beyond the old features*. In
  other words, it is the backward-transfer signal.
* So, without an archive or a generator, **an exact cumulative head cannot learn how new features help old classes.**

**(c) The minimax choice and what each transport does.**
* Under any prior on histories that is symmetric under such label swaps, E[Σ e yᵀ | state] = 0. That is what "lin"
  and "linN" assume.
* "linN" additionally charges the head for the unexplained variance of g on old inputs. That is the ridge-optimal
  correction if e is independent of y and τ on the history.
* Predicted ordering of old-task accuracy: zero < lin ≤ linN ≤ oracle.
  * zero-padding pretends g ≡ 0 on old inputs, yet g ≠ 0 there at test time;
  * the archive-free transports pretend new features are uninformative about old labels: no backward transfer, but
    little damage;
  * the oracle uses Σ e yᵀ, which only it has.
* E1 measures this ordering and the size of each gap.

**Empirical check (E2, mono-ft seed 0, re-parametrisation case).**
* The affine map fitted on current data leaves only 5-10 % of the new features' variance unexplained (resid_frac
  0.046-0.099).
* Yet the transported label statistic B is far less accurate than the Gram S. Relative error vs the oracle recomputed
  on old data:
  * B: 0.70 → 0.36;
  * S: 0.47 → 0.09;
  * stale statistics, no transport: ≈ 0.9-1.0 for both.
* This is RD-4's prediction: the irreducible part is the *label-correlated* residual Σ e yᵀ (plus extrapolation), not
  the residual energy.

**(d) Head error bound.**
* Let Â = Ŝ + Λ, A = S + Λ, ΔA = S − Ŝ and ΔB = B − B̂. Then

  ‖W − Ŵ‖ ≤ ‖Â⁻¹‖(‖ΔB‖ + ‖ΔA‖·‖W‖).

* ΔA and ΔB come from (a).
* When T is fitted on current data, there is an extra extrapolation term Σ_old eτᵀ ≠ 0.
* This is why LDC's nonlinear projectors fitted on current data do *worse* than linear ones (LDC Table 5 [THM-src →
  EMP-src]): extra capacity fits current-data idiosyncrasies that do not extrapolate to old classes.

## 5. Proposition RD-5 (prior transport makes re-parametrisation prediction-exact for any λ)

* Store the prior precision Λ as part of the state, alongside S and B; it is a statistic like the others.
* Under an invertible z′ = Tz, map

  S′ = TSTᵀ, B′ = TB, Λ′ = TΛTᵀ.

  Then W′ = T⁻ᵀW, so predictions are identical for every λ.
* *Proof.* (TSTᵀ + TΛTᵀ)⁻¹TB = T⁻ᵀ(S + Λ)⁻¹B. ∎
* This repairs the non-invariance noted in Q5.4.
* For a non-invertible or approximate T there is no exact repair. The same rule Λ′ = TΛTᵀ (+ λ₀I on the null space)
  is the natural default.

## 6. Proposition RD-6 (low-rank sketches compress the wrong axis)

* A sketch of the input Gram XᵀX (Frequent Directions, rank ℓ; Ghashami et al. 2016 [THM-src]) is a statistic of
  τ = x. By RD-1 it supports only features *linear in x* (with its own approximation error).
* A row coreset (m reweighted rows) gives unbiased statistics for *any* feature, with O(m^{-1/2}) error (Prop 7.7a
  [THM-lab]). That is replay.
* A projected archive {Uᵀx_i} is a latent archive (RD-3) for features that factor through Uᵀx.
* The obstruction to backfilling nonlinear features is the number of *points*, N, not the input *dimension*, p.
* The only N-free exact states are moment tensors of a pre-declared function class (RD-2, RD-3d).

## 7. Summary: transport, exactness, cost

| change of representation | exact archive-free transport? | what it needs | what is lost without data |
|---|---|---|---|
| z′ = Tz + c, any T (incl. compression) | yes: S′ = ASAᵀ, B′ = AB (augmented A) | nothing | nothing (statistics); predictions exact iff Λ is transported too (RD-5) |
| z′ = g(z), g nonlinear (invertible or not) | **no** (RD-1, RD-1.1) | linear in a tracked dictionary on the support (RD-1.2), or the latent archive {z_i} | the statistics of g on the history |
| new block g(x) appended (immutable growth) | only if g = Tτ on history, or g = 0 on history | as above, or zero-support certificate (lab, C-RESG-4) | Σ_old e yᵀ: the backward-transfer evidence (RD-4b) |
| g = poly_p(Uᵀh(x)), h frozen | yes | moments of Uᵀh up to degree 2p (RD-3d) | nothing; the hypothesis class is fixed (RD-2) |
| g arbitrary of h(x), h frozen | yes with the latent archive {h(x_i)} (RD-3a) | N·dim(h) numbers (quantised: RD-3c bound) | — |
| g arbitrary of x | only with the raw archive (Thm 7.3) | N·p numbers | — |

**What this predicts for an architecture that "keeps learning better features without storing data".**
1. Its new features can help *new* classes, i.e. forward transfer and a better prior.
2. They cannot help *old* classes through an exact head. Backward transfer needs a latent archive below a frozen level,
   or a generator.
3. Without care, the old classes are damaged when new features are appended. Zero-padding does this.
4. Linear transport with a residual-noise charge (linN) is the archive-free choice that bounds the damage.
5. The quantity to measure is the gap oracle − linN in old-class accuracy: the price of having no archive.
