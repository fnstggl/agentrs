# Team H — proposed registry edits (for the coordinator to merge; RD's files are not edited)

Checks: `rd_fix_check.py` → `runs/rd_fix_check.json` (LOG bc0ed43b224d). K-RD's counterexamples
(`dni/teams/K/RD/scripts/theory_checks.py`, `theory_check_t4b.py`) were re-read, and their claims are reproduced
where cited.

---

## 1. Corrected statements of RD-1, RD-2 and RD-4 (to replace the text in `dni/teams/RD/THEORY.md`)

### RD-1 (corrected): exact transport ⇔ linearity in the tracked coordinates on the support

Setting as in RD: the tracked map τ: X → ℝ^m contains a constant coordinate, and M is the data support.

**(a) Real targets or real weights.**
- F_B exists for every finite history on M (any non-negative real weights, targets in ℝ^k) iff there is T with
  φ′ = Tτ on M.
- *The "only if" direction uses arbitrary real targets.* Unit weights with real targets suffice: fix the inputs and
  vary δ = y − y′ over ℝ^N.
- *Check.* On M = {0, 1, √2} with τ = (1, z), the real vector δ = (0.233, −0.794, 0.562) has Σ τδ = 1e-16 and
  Σ z²δ = 0.329 ≠ 0. So φ′ = z² is not transportable over real-target histories.

**(a′) Classification data** (unit weights, one-hot targets, i.e. count histories).
- **Sufficient condition for impossibility: a τ-collision.** There are x₁ ≠ x₂ ∈ M with τ(x₁) = τ(x₂) and
  φ′(x₁) ≠ φ′(x₂). Swapping the labels of x₁ and x₂ leaves (S_τ, B_τ, n) unchanged and changes Σ φ′ yᵀ.
  - *Check:* states equal; Σφ′y = 0 vs 1.
- If φ′ is a function of τ but not linear on τ(M), exact transport over count histories holds iff the map from count
  vectors to (S_τ, B_τ, n) separates the count vectors that differ in Σ φ′ yᵀ.
  - It can **succeed** on supports with no integer relations: on M = {0, 1, √2} there are 0 clashes over 4,096
    histories (K-RD, K-T1).
  - It fails on supports with rational structure: on M = {0, 1, 2} there are 324 clashes (K-T1).
  - Real data supports with integer pixel values are of the second kind. That is an observation, not a theorem.

**(b), (c)** Unchanged. K-RD verified both.

**RD-1.1 (corrected).**
- Let φ′ = g∘τ with g invertible. Exact archive-free transport of (S, B) exists iff g coincides with a linear map
  **on τ(M)** (a finite or curved set), not on span τ(M). Invertibility of g is irrelevant to statistics transport.
- *Example:* binary z, g(z) = z³ = z on {0, 1}, so T = id is exact (K-T2; re-checked).
- When g is not linear on τ(M), the old head is still available as a *function*, h_old ∘ g⁻¹. Keeping it means keeping
  the old computation (an immutable pathway), not updating a statistic.
- Under (a′) and on special supports, even this impossibility needs the qualifier "over real-target histories or under
  a τ-collision".

### RD-2 (corrected): inside the exact archive-free class, feature learning = learning the prior

**(a)** Unchanged. A square invertible M gives prior precision λ(MᵀM)⁻¹. Verified.

**(b) Formula corrected.** Let M be k × D with rank k.
- Ridge over z = Mψ equals generalised ridge over ψ restricted to row(M), with penalty λ w_ψᵀ (MᵀM)⁺ w_ψ, where
  **(MᵀM)⁺ = Mᵀ(MMᵀ)⁻²M**. Equivalently, the precision is infinite on null(M).
- RD's "λ(MMᵀ)⁻¹" is k × k and gives the wrong solution in any basis.
- *Derivation:* w_ψ = Mᵀw_z ⇒ w_z = (MMᵀ)⁻¹Mw_ψ ⇒ ‖w_z‖² = w_ψᵀMᵀ(MMᵀ)⁻²Mw_ψ.
- *Check:* the pinv form and the explicit form match the ridge solution; the literal form does not.

**(c) Conditions made explicit.**
- The *hypothesis class* (span ψ) is independent of M for every full-rank M. That part is unconditional and is a
  tautology for linear M.
- The *asymptotic predictor* is independent of M only if:
  1. M is square and invertible;
  2. the population Gram of ψ is non-singular;
  3. **λ/n → 0**.
- With λ ∝ n, as in RD's own runs (λ = n/1000), the predictor stays M-dependent forever.
- *Check:* well-conditioned invertible M, n = 10² … 10⁵. The maximum prediction difference falls from 1.16 to 0.0013
  for fixed λ = 10, but stays at 0.013 for λ = n/1000 and at 1.00 for λ = n/10.
- **Consequence for RD's E3 claims:** "representation learning only changes sample efficiency" holds in RD's runs
  only up to this ridge-induced M-dependence.

**(d)** Unchanged (streaming LDA; prior art per K-RD).

**Scope note (add).** RD-2 assumes the dictionary ψ is declared before the data. Blocks born later are outside the
exact class: see RD-4 and H-T3(a).

### RD-4 (corrected): approximate transport, and what is lost

**(a)** Unchanged (exact error identities, verified by K-RD).

When T is fitted on *current* data, as `rdlib.Stats.grow` does, Σ_old e τᵀ ≠ 0, so Ĉ is not exact either. K-T4's toy
gives Σ_old e = 10.

**(b) Corrected wording.**
- Σ_old e yᵀ is **not identified** by (S_τ, B_τ, n) and the new data. The proof uses a τ-collision with different new
  values, and the general case follows from RD-1's kernel argument over real-target histories.
- Hence no archive-free transport is exact for all histories, and every estimate of this term is
  assumption-dependent.
- **Delete** "an exact cumulative head cannot learn how new features help old classes" (C-RD-4). Non-identifiable does
  not mean inestimable: under a prior in which labels depend on inputs, the Bayes estimate is generally non-zero
  (K-T4b: 85 % of 703 non-trivial fibres).

**(c) Replace entirely.**
- The original statement was: "under any prior symmetric under label swaps, E[Σ e yᵀ | state] = 0; linN is the
  minimax / ridge-optimal choice". **It is false** (K-T4: point-mass prior, E[Σ_A e | state] = −1).
- Replacement, in three parts:
  - **(c1) What linN is.**
    - "lin" / "linN" is Anderson's (1957) factored-likelihood estimate under monotone missingness.
    - Setting Cov(g, y | τ) = 0 on old data is the **conditional-independence assumption (CIA)** of statistical
      matching (Rubin 1986; D'Orazio, Di Zio & Scanu 2006).
    - It is the ML estimate under that model, and is neither minimax nor Bayes in general (K-RD).
  - **(c2) What the state does determine: a Cauchy-Schwarz bound** [THM-ours, H-T3(d)].
    - Take T = least squares of g on τ over the old data, so Σ_old e τᵀ = 0.
    - Then for every old class c,

      h_cᵀ E⁻¹ h_c ≤ RSS_c, where h_c = Σ_old e·y_c, E = Σ_old e eᵀ, RSS_c = n_c − b_cᵀ S_τ⁻¹ b_c.

    - RSS_c is computable from the state. The bound is attained when e is proportional to class c's residual.
    - Consequence: old classes the old features already fit (RSS_c ≈ 0) cannot gain from new features. The
      backward-transfer evidence per new feature direction is at most √(E·RSS_c).
    - E itself is unknown archive-free; linN estimates it as n·Σ̂_e.
    - *Checks:* 0 violations in 100 random class-instances (mean ratio 0.16); equality in the attained case
      (50.234 = 50.234); on the K-T4 toy, |Σ_A e| = 1 = √(E·RSS_A).
  - **(c3) Predicted ordering.** "zero < lin ≤ linN ≤ oracle" is an empirical hypothesis, not a consequence of RD-4.
    - It held in my CLIP check: zero 0.149 < linN 0.624 < archive 0.781 (H-T3 table).
    - K-RD's alternative explanation, that the linN − lin gain is extra ridge, is untested.

**(d)** Unchanged (the head error bound, verified by K-RD).

### RD-5 note (no correction)

RD-5 is correct (K-RD). It is neither implemented in `rdlib` nor tested. The test named
`…predictions_preserved_with_transported_prior` uses λ = 1e-9 and does not transport Λ. Rename the test or add a
λ = 30 test (K-T5: 0.073 vs 1e-15).

---

## 2. Proposed edits to `dni/HYPOTHESES.md`

- **H-A1** (append to evidence).
  - Prop. 3 is restated and proved as H-T1 (dni/teams/H/THEOREMS.md §1).
  - TV and the Neyman-Pearson power were estimated on mix-50 seed 0. The information witness opens 0.839 of new
    rotation inputs at CRG-D's own certified level (0.973 at ε = 0.01), against 0.151 realised. So **≥ 81 % of the
    rotation lockout is the gate's discriminator and calibration budget, not information.**
  - On CIFAR class-IL, a CLIP gate with the same 50-image buffer certifies 0.26-0.87, against pixel gates at
    0.03-0.15.
  - The certified average level is ≈ 1/b for b calibration points per old task (0.020 at b = 50) under any α
    schedule. The horizon-free schedule is α/k.
  - Evidence: LOG 3a0a01e55cbb, f931d4b0788b, 8ddf0cd0eb70.
- **H-B2** (append): "Theory corrections to RD-1, RD-2(b, c) and RD-4(b, c), with the replacement bound RD-4(c2): see
  dni/teams/H/PROPOSED_REGISTRY_EDITS.md; LOG bc0ed43b224d."
- **H-I2-3** (append):
  - On CRL (world seed 0, K = 64 and 128), no committed head inherits error from its closure. The cascade shows up as
    *non-commitment* (H-T2(d)).
  - Naive dependent re-binding harms 10 % of dependents in data-poor (K = 12) synthetic worlds and is exactly harmful
    under compensation (child error 0 → 0.52). **The remedy must be versioned supersession validated on fresh task
    data, not re-binding** (H-T2(e)).
  - LOG e4f4c7fe2d81.
- **New rows (Team H):**

| id | RQ | hypothesis (falsifiable) | decisive discovery test | status | owner | evidence |
|---|---|---|---|---|---|---|
| H-H1 | E | Archive-free growth with exact statistics can satisfy at most two of {exact head over all past data, genuinely grown features, old-class heads using them} (H-T3(a)). Versioned growth (exact per-version readouts) has zero version forgetting and fresh-level plasticity, so its label-free loss equals the selection error | any stream: versioned vs pre-declared vs transported vs archive, at equal final width; report the oracle-minus-label-free selection gap | supported (discovery, 1 seed): CLIP Split CIFAR-100 10×10: versioned 10/10 bitwise, plasticity 1.00, oracle 0.956 vs label-free 0.780; pre-declared 0.777; linN-transported grown blocks 0.624 (random) / 0.593 (learned); archive 0.781 | H | LOG 76a14b0d8817 … fbc6acc5defe |
| H-H2 | E | For label-free certified isolation, the certified open fraction is β\*(1/(bk)), which decays with the number of births k on overlapping regimes even with unlimited capacity (H-T1(e)) | anti-aliased rotation stream (gaps ≤ 10°): certified open fraction vs k, with an ample-data witness | open (the late/early drop 0.84 → 0.71 on the NN-rotation stream is suggestive only) | H | LOG 3a0a01e55cbb |
| H-H3 | E / B | A per-task *selector* measured against its information bound min π·(1 − TV̂) is the decisive retention metric for expandable learners on overlapping streams (H-T3(b3)); designs should be compared on selection error, not on protection | report the selection gap and TV̂ for every routed or versioned learner (RI §6.3 item 5) | proposed protocol | H → R8 / J | — |

---

## 3. Proposed entries for `dni/FAILED_IDEAS.md`

- **[F-H-1] mnist_shift rotation tasks as "overlapping regimes".**
  - What happened: the lab's nearest-neighbour `_rotate` leaves an angle-specific pixel-duplication fingerprint. A
    5°-apart pair has TV ≥ 0.95 (AUC 1.00), against 0.41 (AUC 0.81) for anti-aliased rotation.
  - What it taught: on this generator, rotations are *separable* regimes. Every "overlap" conclusion drawn from them
    is a statement about weak gates (F-A-1, F-A-4, F-K-2 rotations, H-A4's rationale). A genuine-overlap control
    needs an anti-aliased rotation with small gaps.
  - Evidence: LOG 8ddf0cd0eb70; dni/teams/H/runs/t1_rotpair*.json.
- **[F-H-2] Archive-free linear (linN) transport of grown blocks, on a frozen CLIP representation.**
  - What happened: −0.15 (random blocks) and −0.18 (learned blocks) against pre-declared random features or a latent
    archive, at equal final width. Zero-padding collapses to 0.149.
  - What it taught: the trilemma (H-T3(a)) costs more than feature learning gains (+0.004 with complete statistics).
  - Evidence: LOG 1e17c3afa276, 4b6df4f7edca, 6491c3e75650.
- **[F-H-3] Naive dependent re-binding after supersession in immutable libraries.**
  - What happened: child error 0 → 0.52 under parent inversion; 10 % of dependents worse at K = 12.
  - What it taught: majority-vote dependents compensate systematic parent errors. Version instead and validate
    pointer moves on fresh data.
  - Evidence: LOG e4f4c7fe2d81.

## 4. Proposed note for `dni/FRONTIER.md` §7 (wave-2 findings)

- **Retention theory (Team H).**
  - The impossibilities that bind expandable designs concern selection (information), backward transfer without an
    archive (statistical completeness) and depth in immutable libraries. None concerns capacity.
  - Versioned growth with exact statistics retains every version bitwise and acquires at fresh level. Its label-free
    loss is exactly the selection error: 0.176 on CLIP Split CIFAR.
  - Prop. 3's information price does not explain any lab failure so far. Gates fail through representation and
    calibration budget.

---

## 5. Wave 2 (label-free selection for versioned growth): proposed registry edits

**HYPOTHESES.md: new rows.**

| id | RQ | hypothesis | test | status | owner | evidence |
|---|---|---|---|---|---|---|
| H-H4 | E / F | An archive-free selector built from stored statistics closes ≥ 50 % of versioned growth's label-free gap on CLIP Split CIFAR | 14 selectors, 3 seeds | **refuted** (discovery): best 0.7765 vs oracle 0.955. An all-data 100-way MLP reaches only 0.80, so ≈ 87 % of the gap is task-IL vs class-IL difficulty, not selection | H | LOG 22fe7ffb2057, a36284287a21, d94fc7f5ce8b |
| H-H5 | E / F | Versioned growth + the best selector beats the single joint exact head on class-IL | paired over seeds | **refuted; kill criterion met:** +0.002 on CLIP (only with the joint head itself as selector), −0.002 from scratch. Proposition W2-1: versioned acc ≤ selector task-ID acc, and every other selector's task-ID acc (≤ 0.765) is below the joint head's class acc (0.774) | H | same + a0b7e0d255c2, 606fde918468 |
| H-H6 | E / B | From scratch, versions with learned frozen blocks + an archive-free selector beat the random-feature exact head and equal-byte replay | RD's 8-task stream | **refuted** (2 seeds): 0.391 vs 0.393 (killer) / 0.3915 (replay, seed 0). Selection accuracy 0.46, while a CLIP witness on the same images reaches 0.82: the gap is representational | H | a0b7e0d255c2, 606fde918468 |
| H-H7 | E | On smooth-rotation mnist_shift (domain-IL), versioned + label-free selection ≥ the global exact head and equal-byte replay | 20 tasks | **refuted** (1 seed): 0.855 vs 0.8685 (global head) and 0.862 (replay); oracle 0.8965 | H | bd32fd80b9d5 |

**FAILED_IDEAS.md: proposed entry.**
- **[F-H-4] Label-free versioned growth on class-incremental streams.**
  - What happened: on CLIP Split CIFAR (3 seeds), from-scratch Split CIFAR (2 seeds) and smooth rotations (1 seed), no
    archive-free selector beats the single joint exact head over the shared features. The tests covered own-space
    calibrated energy and typicality, shared-space Gaussian mixtures (LDA / QDA / per-class), a synthetic-sample selector
    head, product-of-experts and NC-route. The best result is the joint head used as the selector (+0.002).
  - What it taught:
    - Selection caps class-IL accuracy, and the joint head is already the best archive-free selector (Proposition
      W2-1).
    - Versioning's oracle number is task-IL, not reachable label-free: an all-data MLP gets 0.80 on CLIP.
    - Versioning pays only with legitimate task context or separable tasks.
  - Evidence: dni/teams/H/RESULTS_W2.md.

**FRONTIER.md: proposed note.** Versioned growth keeps zero forgetting and fresh plasticity, but label-free class-IL
accuracy never exceeds one joint exact head (Team H W2). The developmental family's remaining class-IL headroom lies in
shared representation or nonlinear joint training (≤ 0.025 on CLIP; large from scratch, where the learner's task
identification is 0.46 against 0.82 achievable from the images), not in selection.
