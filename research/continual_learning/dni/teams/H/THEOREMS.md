# Team H — decision-relevant retention theorems (RQ-E)

Team H, DNI wave 2, 2026-12-10. Discovery mode. Tags: [THM-ours] proved here; [THM-lab] proved earlier in this lab
(file and number given); [THM-src] from a cited source. Every check ran on CPU 49 with one numerical thread. It used
the training and validation splits only, never test data. Run ids are in `dni/lab/LOG.jsonl`, team H
(`runs/record_ids.json`).

Abbreviations used below:
- RG = `theory/RETENTION_GUARANTEES.md`
- RI = `theory/ROUTING_IMPOSSIBILITY.md`
- FT = `theory/FORGETTING_THEORY.md`
- TX = `theory/FORGETTING_TAXONOMY.md`
- A1 = `dni/teams/A/PROPOSAL_A1.md`
- K-A, K-RD = the critiques in `dni/teams/K/A` and `dni/teams/K/RD`

## 0. Summary

| # | result | what it decides | numerical check (run id) |
|---|---|---|---|
| **H-T1** | **Label-free certified retention: the overlap price, clean.** Suppose a predictor keeps an old function exactly on a region R that is decided from x alone and covers 1 − ε of the old input law. Then it leaves at least 1 − β\*(ε) ≥ 1 − ε − TV of the new task's inputs to the old function. β\* is the Neyman-Pearson power. The certifiable ε has a floor of 1/(m+1). Over a stream, the average-forgetting certificate is ≈ 1/b, where b is the number of calibration points per old task. The horizon-free schedule is ε_k = α/k. | Prop. 3 is real and capacity-free, so growth does not escape it. **But on the lab's streams it is not what binds.** On mix-50 rotations the information permits 0.84 of new inputs to open at Team A's own certified level, against 0.15 realised. On CIFAR class-IL, a CLIP gate with the same 50-image buffer certifies 0.26-0.87, against 0.03-0.15 for the pixel gate. Certified isolation is limited by its gate's representation and its calibration budget, and its plasticity decays with the number of births. | 8ddf0cd0eb70, 3a0a01e55cbb, f931d4b0788b |
| **H-T2** | **Immutable compositional libraries.** (a) A unit's error is at most the sum of the own-errors over its closure. (b) Moving a unit to another context costs at most the TV of its interface law. (c) The bound is tight for injective downstream maps. (d) An evidence gate turns the cascade into non-commitment above a threshold error ε\*(K). (e) Re-binding a dependent to a superseding parent is safe only if the dependent is compensation-free. Otherwise it needs the dependent's data, or a latent archive of the common frozen ancestors. Versioning is always safe. | Immutable libraries retain bitwise, but their acquisition at depth is limited by the closure error budget. "Dependent re-binding" (the H-I2-3 remedy) is unsafe without data. Supersession with evidence-based pointer moves (versioning) is the safe primitive. | e4f4c7fe2d81 |
| **H-T3** | **Growth + exact statistics, archive-free: a trilemma.** Three properties: (E) an exact head over all past data; (G) genuinely grown features; (B) old-data heads that use the grown features. At most two can hold. **Versioned growth gives (E)+(G).** It has zero forgetting of every version and acquisition at a fresh learner's level, by construction. Its only end-to-end loss is the selection error, which H-T1 / RI bound from below. A latent archive below a frozen level gives all three. | It answers §11's "doesn't stop changing" requirement exactly. Retention and persistent acquisition are achievable together. The remaining loss is **label-free selection**, which growth cannot remove. On CLIP Split CIFAR it is 0.956 (oracle selection) vs 0.780 (label-free selection). Archive-free transport of grown blocks costs 0.15-0.18. | 76a14b0d8817 … fbc6acc5defe |
| §4 | Impossibility ledger: the assumption each impossibility needs, and whether growth or context escapes it. | It stops fixed-capacity results from being used against expandable designs. | — |

---

## 1. H-T1 — label-free certified retention: the overlap price (clean Prop. 3)

### 1.1 Setting and assumptions

At growth event k, the old input law is the mixture P_k = Σ_{j<k} π_j P_j (Team A: π_j = 1/k). The new task has
input law Q_k and target map y_new. The deployed predictor is f_k with f_k(x) = f_{k−1}(x) for x ∈ R_k.

- **(A1) Single-sample, label-free gating.** Whether x ∈ R_k is a measurable function of x and of the learner's state.
  It does not use a task label, other test inputs or a history window.
- **(A2) Exact retention on R_k.** f_k = f_{k−1} on R_k (bitwise, as in A1 Prop. 1).
- **(A3) Coverage.** P_k(R_k) ≥ 1 − ε_k. Under split conformal this holds in expectation over the calibration draw.

**Not assumed:** fixed capacity, a particular architecture, a learning rule, a parametric family.

### 1.2 Theorem H-T1 [THM-ours]

**(a) Neyman-Pearson ceiling.**

  Q_k(R_k^c) ≤ β\*_k(ε_k) := sup{Q_k(A) : P_k(A) ≤ ε_k} ≤ ε_k + TV(P_k, Q_k).

If R_k depends on x only through a score s(x), the same holds with s#P_k and s#Q_k. These are no larger than the raw
quantities, by data processing.

**(b) Price on the new task.** Let E_k = {x : f_{k−1}(x) ≠ y_new(x)}. Then

  err_new(f_k) ≥ Q_k(E_k) − β\*_k(ε_k).

In class-incremental learning, f_{k−1} never outputs a new class, so Q_k(E_k) = 1. Hence new-task accuracy is at most
β\*_k(ε_k) ≤ ε_k + TV.

**(c) Finite calibration.** Let R_k = {s ≤ τ}, with τ the r-th smallest of m old calibration scores that are
exchangeable with fresh old inputs. Then E[P_k(s > τ)] ≤ 1 − r/(m+1) =: ε_k. Team A's rule is
r = min(m, ⌈(m+1)(1−α)⌉), which gives **ε_k ≥ 1/(m+1) for every α**: the level falls back to the maximum score.

**(d) A stream of births.**
- Setting: calibration pools b points per old task, so m_k = b·k.
- Then, in expectation over calibration draws, the average forgetting over J tasks is

  (1/J) Σ_j F_j ≤ (1/J) Σ_{k=1}^{J−1} k·ε_k.

- Consequences:
  - Since ε_k ≥ 1/(bk+1), the certifiable average level is **≈ 1/b whatever the schedule.**
    - b = 50 gives 0.0196 (J = 50), 0.0198 (J = 100) and 0.0200 (J = 1000). This is K-A V1's "0.020", derived.
  - The schedule ε_k = α/k gives α(J−1)/J for every J, so it is **horizon-free**. It needs m_k + 1 ≥ k/α, i.e.
    b ≳ 1/α.
  - Team A's summable schedule α·6/(π²k²) is stricter than needed by a factor of about k. Because β\* increases with ε,
    it lowers the open fraction and buys nothing in the average bound.
  - Pooled calibration bounds only the average. For one old task the per-birth leakage can be k·ε_k. A **per-task**
    certificate over H later births needs about H/α calibration points per task.

**(e) The price grows with stream length.** With ε_k ≈ 1/(bk), the new-task open fraction is β\*_k(1/(bk)), which
decreases in k whenever the regimes overlap. Certified label-free isolation therefore *loses plasticity over the
stream even with unlimited capacity*. This plasticity loss is not caused by capacity.

**Proof.**
- (a): Q(R^c) is the power of a test of level P(R^c) ≤ ε, so it is at most the Neyman-Pearson power β\*(ε). Also
  Q(A) ≤ P(A) + TV for every A. Data processing: A = {s ∈ B} gives Q(A) = s#Q(B).
- (b): err ≥ Q(R ∩ E) ≥ Q(E) − Q(R^c).
- (c): the standard split-conformal rank argument. The rank of a fresh old score among the m+1 exchangeable scores is
  uniform, so P(s_new > s_(r)) ≤ (m+1−r)/(m+1).
- (d):
  1. On ∩_{k>j} R_k the output equals f_j exactly. With a [0, 1] loss, F_j ≤ P_j(∪_{k>j} R_k^c) ≤ Σ_{k>j} P_j(R_k^c).
  2. Swap the sums: Σ_j Σ_{k>j} P_j(R_k^c) = Σ_k Σ_{j<k} P_j(R_k^c) = Σ_k k·P_k(R_k^c) (equal weights). Take
     expectations and apply (c).
  3. For ε_k = α/k the sum is α(J−1).
- (e): β\* is non-decreasing in ε. ∎

**Which assumption each part needs.** (a)-(b) need only A1-A3. The price shrinks or vanishes when one of them is
relaxed:
- **A1 relaxed to a context of W i.i.d. inputs from the same task.** Replace P and Q by P^⊗W and Q^⊗W. Then
  1 − TV ≤ BC^W (RI Lemma Q2), so the price decays exponentially in W.
- **A2 relaxed to statistical retention.** The new function may take over where it is also right for the old tasks:
  regimes that agree on the overlap (Δ = 0, RI §1) pay nothing.
- **Q_k(E_k) small.** The old function is already right on the new inputs.

Growth appears nowhere in (a)-(e). Adding capacity does not escape them.

### 1.3 Numerical checks

**Exact case (`runs/t1_gauss.json`).**
- Setting: P = N(0, 1), Q = N(μ, 1), score s = x (the Neyman-Pearson statistic), μ ∈ {0.5, 1, 2, 4},
  α ∈ {0.01, 0.05}, m ∈ {50, 1000}, 2,000 calibration draws.
- All 16 cells satisfy mean open ≤ ε + TV.
- Mean FPR matches the certified ε:
  - m = 50, α = 0.01: ε = 1/51 = 0.0196 against a measured 0.0197. The fallback level is reproduced.
  - m = 1000, α = 0.05, μ = 2: open 0.637 against β\* = 0.639.

**The lab's rotation stream is separable by resampling artifacts** (`t1_rotpair*.json`).
- Witness: an MLP two-sample classifier trained on 15k vs 15k MNIST-train images and evaluated on MNIST-val.
- TV lower confidence bound (DKW, 95 %) by rotation gap:

| rotation gap | 0° (same law) | 5° | 10° | 20° | 45° | 90° | 180° |
|---|---|---|---|---|---|---|---|
| lab's nearest-neighbour `_rotate` | 0.000 (AUC 0.50) | 0.952 | 0.954 | 0.943 | 0.950 | 0.951 | 0.954 |
| same, images 2×2 average-pooled | 0.000 | 0.789 | 0.841 | 0.913 | 0.932 | 0.951 | 0.953 |
| **anti-aliased rotation** (4× bilinear) | 0.000 | **0.405** | **0.635** | 0.815 | 0.926 | 0.947 | 0.956 |
| anti-aliased: NP power at ε = 0.01 | 0.01 | 0.265 | 0.50 | 0.75 | 0.97 | 1.00 | 1.00 |

- Nearest-neighbour resampling leaves an angle-specific pixel-duplication fingerprint.
- A 5°-rotated task is therefore identifiable from one image with AUC 1.00. Smooth rotation gives AUC 0.81.

**Team A's certified gate, mix-50 seed 0** (`t1_mix50.json`; 24 rotation births k ≥ 2; transforms re-derived from
the stream's RNG and verified bit-equal).
- **Team A (logged).** Fraction of new inputs with the gate fully open: **0.151** (late births k ≥ 25: 0.066).
- **My replica of its discriminator.** A 784-64-1 MLP trained on 50 old images per task, with the summable α and
  conformal calibration on the other 50 images: **0.152**. This validates the pipeline.
- **Information witness at Team A's own certified level ε_k = 1/(50k+1) (0.0004-0.0099).** A 784-256-256-1 MLP trained
  on 15k old-mixture vs 15k new images, with 25k old calibration points, gives a certified open fraction of
  **0.839** (late births 0.706). Held-out FPR is 0.002.
- **The same witness at ε = 0.01 and ε = 0.02:** 0.973 and 0.994. The TV lower bound is 0.94 (AUC 0.999).
- The forced lockout at Team A's level is therefore ≤ 0.16, against the 0.85 Team A realised. **At least 0.69 of that
  0.85 (81 %) comes from the gate's discriminator, its 50-image buffer and the 1/(50k+1) fallback, not from
  information.**
- Team A's open fraction tracks the angular distance to the nearest old rotation (correlation 0.91). The witness opens
  regardless.
- Caveat: much of the witness's separation on near angles uses the resampling fingerprint above. On a genuinely
  overlapping (anti-aliased) rotation stream the forced price at late births would be substantial: 0.27-0.50 NP power
  at 5-10° pairwise.

**Split CIFAR-100, seed 0, T = 20, class-incremental** (`t1_cifar.json`). The table gives the fraction of the new
task's images that can be *certified open* at conformal level ε, and the TV lower bound.

| old → new | witness | TV LCB | open @ ε≈0.01 | open @ 0.02 | open @ 0.05 |
|---|---|---|---|---|---|
| 0 → 1 | pixel small CNN (Team A's Disc), 50 imgs / old task | 0.34 | 0.145 (ε=1/51) | 0.145 | 0.175 |
| | pixel wider CNN, all old images | 0.36 | 0.25 | 0.37 | 0.49 |
| | **CLIP + logistic, the same 50 imgs / old task** | 0.70 | **0.868** (ε=1/51) | 0.868 | 0.881 |
| | CLIP + logistic, all old images | 0.71 | 0.70 | 0.83 | 0.91 |
| 0-9 → 10 | pixel small CNN, 50 / task | 0.21 | 0.11 | 0.15 | 0.23 |
| | CLIP, 50 / task | 0.63 | 0.42 | 0.52 | 0.71 |
| | CLIP, all | 0.70 | 0.51 | 0.61 | 0.76 |
| 0-18 → 19 | pixel small CNN, 50 / task | 0.30 | 0.03 | 0.08 | 0.15 |
| | CLIP, 50 / task | 0.64 | 0.26 | 0.39 | 0.62 |
| | CLIP, all | 0.70 | 0.43 | 0.55 | 0.72 |

- The pixel numbers reproduce Team A's ceiling diagnostic (0.09-0.29 at α = 0.01).
- CLIP is a valid *witness* for the information in the input laws: any held-out classifier lower-bounds TV.
- The open fraction falls with the number of old tasks (0.87 → 0.42 → 0.26 at a 50-image buffer). That is (e).
- Single-draw FPRs on 250 old validation images scatter around ε (0.008-0.064). The guarantee is in expectation over
  the calibration draw, and with m = 50 the maximum-score threshold is very noisy.

### 1.4 What H-T1 decides

1. **Prop. 3 survives as a theorem, but it did not cause any failure the lab has recorded.**
   - F-A-4 ("the certified gate never opens on class-IL CIFAR") and the rotation lockout (F-K-2) are failures of the
     gate's *representation and calibration budget*.
   - "Label-free certified isolation fails where new and old inputs overlap" should read: "… where the learner's gate
     cannot separate them at level 1/(b·k)".
2. The binding parameter is b, the calibration points per old task, not the α schedule. ε_k = α/k with b ≥ 1/α is
   the correct horizon-free design.
3. Even with a perfect discriminator, the certified open fraction is β\*(1/(bk)), so a certified-isolation learner
   **slows down as the stream grows** whenever regimes overlap.
4. **Benchmark finding (for R8 / J).** mnist_shift rotation tasks are identifiable from one image because of
   resampling artifacts. "Rotations = overlapping regimes" is false for this generator. Use an anti-aliased rotation,
   plus angle gaps of 10° or less, to get genuine overlap.

---

## 2. H-T2 — immutable compositional libraries: cascade, starvation and safe re-binding

### 2.1 Setting

- **Units.** A library holds units u with parents π_u, which are earlier units or raw inputs. Interfaces are discrete:
  tokens or bits.
- **Maps.** Unit u's frozen map is T_u, and v_u(x) is its computed value.
- **Ideal values c_u(x).** For raw inputs, c = x_i. For a unit admitted as the head of a task with target concept c,
  c_u = c. For a helper with no target, c_u := T_u(c_{π_u}) (no own error by definition).
- **Errors** under an input law μ:
  - own error e_u(μ) = P_μ(T_u(c_{π_u}(x)) ≠ c_u(x)), the error with *ideal* parents;
  - total error E_u(μ) = P_μ(v_u(x) ≠ c_u(x)).
- cl(u) is u together with all its ancestors.

This covers:
- EGL modules (positions × modules, with tape-level exact match);
- CRL units;
- LIBRA entries (with an execution trace as the "unit" sequence).

### 2.2 Theorem H-T2 [THM-ours; (a)-(c) are elementary, (d)-(e) are new as statements about these learners]

**(a) Cascade bound.**

  E_u(μ) ≤ P_μ(∪_{w∈cl(u)} {T_w(c_{π_w}) ≠ c_w}) ≤ Σ_{w∈cl(u)} e_w(μ).

Each closure member is counted once, however many paths reach it.

**(b) Context shift.**

  e_w(μ′) ≤ e_w(μ) + TV(c_{π_w}#μ, c_{π_w}#μ′).

A frozen unit reused in a new context errs at most by the shift of its interface law. Interface-law invariance makes
the term zero. EGL's permutive primitives preserve the uniform tape law; that is D1 §3's premise.

**(c) Tightness.** Suppose every map downstream of a stage is injective on the arising values, and the error events
of distinct stages are independent. Then E = 1 − Π(1 − e_w) ≥ Σe_w − ½(Σe_w)². Permutive primitives never mask an
upstream error, so depth costs linearly. Many-to-one (boolean) maps can mask errors, giving E ≪ Σe.

**(d) Evidence starvation.**
- Gate: admit a hypothesis h for a task with K examples iff L_struct(h) + m + L_data(y | h) < L_null(y).
- With the deterministic code L_data ≈ K·h₂(ε̂) + O(log K), only hypotheses with training error ε̂ < ε\*(K) are admitted,
  where

  h₂(ε\*) ≈ H(y) − (L_struct + m + O(log K))/K.

- A child is admissible only if its own error plus the error it inherits from its closure, plus label noise, stays
  below ε\*(K).
- **Under evidence gating, the cascade therefore shows up as non-commitment (lost acquisition) rather than as error
  propagation.** The sample threshold K\* grows like 1/(H(y) − h₂(ε_inh)).
- With CRL's det code on its world (about 62 pool units, f3 / f2 structures, margin 8, balanced labels):
  - ε\*(64) ≈ 0.09-0.14, i.e. ≈ 0.04-0.09 of inherited error once the 5 % noise is subtracted;
  - ε\*(128) ≈ 0.20, i.e. ≈ 0.15 inherited.
  - These are approximate: hand-computed from PROPOSAL_I2 §A.2.

**(e) Safe re-binding.** Let u′ supersede u (same target c_u). Let v be a frozen dependent whose table T_v was
fitted on v's task data under the old value v_u. Re-binding means v′ = T_v(v_{u′}, other parents).

- **(e1) Exact safety.** v′ = v on a domain D whenever v_{u′} = v_u on D (sufficient), or more generally whenever T_v
  is insensitive to the changed cells.
- **(e2) Monotone improvement.** Suppose three things hold:
  - T_v is compensation-free (e_v = 0 on the relevant cells);
  - u′ is a pure correction ({v_{u′} ≠ v_u} ⊆ {v_u ≠ c_u}, with v_{u′} = c_u there);
  - v's other parents are exact.

  Then E_{v′} ≤ E_v.

  Large-sample sufficient condition for a majority-vote T_v to be compensation-free:
  P(v_u ≠ c_u | v's input cell κ) < ½ for every cell κ.
- **(e3) Compensation hazard.** If the parent's conditional error exceeds ½ on some child cell, the child's majority
  vote has learned the parent's error. Naive re-binding then corrupts v on that cell.
- **(e4) Re-fitting needs data.** v's stored cell counts under u do not determine its counts under u′. Two histories
  can have identical (v_u, x₂, y) counts and different (v_{u′}, x₂, y) counts. An exact re-fit needs the multiset
  {(h(x_i), y_i)} for the frozen common ancestors h of u, u′ and v's other parents (RD-3, a latent archive), or the raw
  data.
- **(e5) Versioning is always safe.** Keep v bound to u and admit v″ = T″(v_{u′}, …) as a new unit. Move the task's head
  pointer only on evidence from fresh task data (CRL's supersession). v keeps zero forgetting, and the pointer move has
  the held-out test's statistical guarantee (for example Hoeffding).

**Proof.**
- (a): if every w ∈ cl(u) maps its ideal parents correctly, then by induction in topological order every value in the
  closure equals its ideal value. Then apply the union bound.
- (b): e_w is the probability of a fixed set of parent patterns, and |μ(A) − μ′(A)| ≤ TV.
- (c): under injectivity the composite is wrong iff some stage is wrong. Independence gives the product.
- (d): substitute the code lengths. h₂ is increasing on [0, ½].
- (e1): substitution.
- (e2): on inputs where u was wrong and u′ corrects it, v′ receives ideal parents and T_v is correct there. Elsewhere
  v′ = v.
- (e3): majority vote on cell κ = (a, b) returns g_v(¬a, b) when the inputs whose ideal parent value is ¬a are the
  majority.
- (e4): the two-history construction is in `cascade_check.py rebind`. It is the same swap argument as RD-4(b).
- (e5): Theorem 1 of RG for v; a held-out test for the pointer. ∎

### 2.3 Numerical checks (`runs/t2_*.json`, run e4f4c7fe2d81)

**Synthetic boolean DAGs.**
- Setting: 5 worlds; 24 raw bits; 6 levels × 8 units; fan-in 2-3; majority-vote tables from K ∈ {12, 32, 64, 256}
  noisy examples. Tables are fitted either on ideal parents or on the learner's own parents (as CRL / EGL do).
- (a) is never violated, across 40 learner-world cells.
- At K = 12 ("own" fit), level 6 has E = 0.11-0.26 against a bound of 0.32-1.0. Boolean maps mask much of the cascade.

**Injective chains** (random permutations of Z₆₄, 200 repetitions per cell).
- E sits within 0.006 of 1 − Π(1 − e) in every cell.
- The union bound is tight at small D·e (D = 2, e = 0.02: E = 0.0374 against a bound of 0.0378).
- It is loose at large D·e (D = 16, e = 0.1: 0.81 against 1.61).

**(b) Context shift.** Bernoulli(0.75) inputs instead of uniform: no violation; the largest slack is −0.044.

**I2's CRL** (world seed 0, the run_toy defaults, 5 % noise).
- (a) holds for all 32 (K = 64) and 47 (K = 128) committed heads.
- **No committed head inherits any error.** The inherited share of the bound is 0 at every level. Committed heads' errors
  are their own errors (level means 0.02-0.15).
- Commitment against the error of the best library surrogate of each true parent:
  - at K = 64: 96 % of tasks commit when every parent has a near-exact surrogate (error ≤ 0.005, n = 24); 0/1 commit at
    0.03-0.1; 7/13 commit above 0.1;
  - at K = 128: every task commits (38/38), including 6/6 above 0.1.
- This is consistent with (d), since ε\* rises with K. But the measure is confounded: helpers can reconstruct a poor
  parent. It is one seed and small n, so it is not a test.

**Re-binding.**
- **Consistently inverted parent** (computes NOT XOR; child fitted on it): child error goes from 0 to **0.519** after
  naive re-binding. That is (e3).
- **One flipped parent cell** (parent error 0.25): the child tables are compensation-free. Re-binding gives child error
  0.13 → 0, 0.25 → 0 and 0.12 → 0 for AND / XOR / OR. That is (e2).
- (e4): the two-history construction is verified. Old counts are equal and new counts differ.
- **Random worlds** (correct every level-2 unit, keep the dependents' tables):
  - at K = 12, **10 % of dependents get worse** (largest increase +0.091), 41 % get better, and the mean change is
    −0.013;
  - at K = 48, 0 % get worse and 10 % get better.
  - Naive re-binding is usually beneficial but **not safe**. It harms exactly in the data-poor regime where dependents
    compensate.

### 2.4 What H-T2 decides

- **Retention.** An immutable library's retention is exact (RG Thm 1), so its weaknesses are on the acquisition side:
  - the closure error budget Σ_{cl} e_w bounds the correctness of deep composites;
  - an evidence gate turns that budget into starvation (I2's 82 % of L5 uncommitted at K = 64 fits ε\*(64) ≈ 0.1);
  - accessibility under a fixed search budget is a separate loss (H-I1-2).
- **Design rule.** To guarantee composite error ≤ ε for a closure of size c, admit units at ≤ ε/c. Alternatively, rely
  on masking, but only after measuring it. EGL's permutive interface gets no masking.
- **H-I2-3's proposed remedy, "supersession with dependent re-binding",** is safe only for compensation-free dependents.
  Without the dependents' data that property cannot be verified. Use versioning (e5) instead, and re-validate pointer
  moves on fresh task data. A latent archive of the frozen ancestors' values per closed task would make exact re-fits
  possible (e4).

---

## 3. H-T3 — growth plus exact statistics: what can co-exist archive-free

### 3.1 Setting and definitions

**Archive-free exact-statistics learner (AFX).** Its persistent state consists of three things:
- an append-only bank of frozen feature blocks ψ_b, with birth times t_b;
- additive second-moment statistics of the tracked map τ (every block, from its birth on) and the targets;
- frozen, materialised readouts.

It keeps no raw inputs and no latent codes.

**Definitions.**
- **(E) Exact head.** A deployed head over features Φ is exact if it equals the joint ridge solution on all the data it
  serves (to solver precision).
- **(G) Genuine growth.** ψ_b is genuinely grown if it is not a function of the map tracked before t_b on the data
  support (the strong form), or not a linear function of it (the weak form). Otherwise, RD-1 / FT Thm 7.2(d)
  transport it exactly and it adds nothing.
- **(B) Backward transfer through growth.** A deployed head for data before t_b gives ψ_b non-zero weight.

**The §11 targets.**
- **ZIDF** (zero irreversible destructive forgetting, TX 2.8 with recovery budget β = 0 new data): every capability's
  performance is recoverable from the retained state by a declared computation.
- **PA** (persistent acquisition): for every task t, acquisition under oracle selection is at least the fresh learner's,
  minus δ, with no trend over the stream.

### 3.2 Theorem H-T3 [THM-ours; (a) assembles RD-1, RD-4(b) and FT 7.3 into one statement, (b)-(d) are new]

**(a) Trilemma.** On every stream, an AFX learner can satisfy at most two of (E), (G) and (B).

Each pair is achievable:

| pair | construction | what it gives up |
|---|---|---|
| (E)+(B) | a pre-declared bank (FT Thm 7.5) | the class is fixed at t = 0 (RD-2); D² state |
| (E)+(G) | versioned readouts, (b) below | backward transfer |
| (G)+(B) | transport (linN), approximately | exactness; the error is given by RD-4(a) |

With an archive of the image of a frozen lower level h through which ψ_b factors (RD-3), all three hold, at a cost of
N·dim(h) state.

*Proof of the impossibility.*
1. Strong form. Suppose x₁ ≠ x₂ in the support have τ(x₁) = τ(x₂) and ψ_b(x₁) ≠ ψ_b(x₂).
   - Take two pre-birth histories that differ only by swapping the one-hot labels of x₁ and x₂.
   - Every AFX state component is a function of the additive τ-statistics, and those are identical.
   - The exact joint head over [τ, ψ_b] differs, because A is the same while B changes by
     (ψ_b(x₁) − ψ_b(x₂))(y₁ − y₂)ᵀ ≠ 0.
2. Weak form (ψ_b = g∘τ with g not linear on τ(M)).
   - The statistic is not identified over histories with real targets or real weights. This is RD-1(a), corrected
     scope in PROPOSED_REGISTRY_EDITS.
   - On special finite supports with one-hot unit-weight data it can be identified (K-T1). That is why the strong form
     is stated. ∎

**(b) Versioned growth meets ZIDF and PA, modulo selection.**

Construction, at each task t:
1. Add a block ψ_t, fitted on task t (any block learner; read-only access to older blocks).
2. Fit an exact readout r_t over [ψ_1 … ψ_t] on task-t data.
3. Freeze both.

Then:
- **(b1) Retention.** Every r_t ∘ Φ_t is bitwise retained on *all* inputs forever. This is RG Thm 1, at the level of the
  function.
- **(b2) Acquisition.** r_t's fit depends only on task t's data, ψ_t and the frozen older blocks. No state component
  accumulated over the stream constrains it. Its hypothesis class contains the fresh learner's (ridge over ψ_t alone).
  The learner therefore has **no state-driven plasticity-loss mechanism**, in contrast to:
  - shared heads, whose fit on task t is pulled by all past statistics;
  - protected parameters, whose free capacity shrinks (FT Prop 3.5);
  - certified gates, whose open fraction shrinks (H-T1(e)).

  More features can still over- or under-fit, so "≥ fresh" is a containment of classes plus a measured plasticity, not
  an inequality of held-out accuracies.
- **(b3) Selection.** Without labels, a selector σ(x) ∈ {1..t} picks the version. Then

  err_e2e(task t) ≤ err_within(r_t) + P_t(σ ≠ t).

  P(σ ≠ t) is the *only* term that can grow with the stream, as more versions compete. It is bounded below by RI
  Thm R1/Q4 (min π·(1 − TV) per pair). For a *certified* selector it is also bounded by H-T1.
- **(b4) An exact selector.** If σ is itself an exact cumulative head over a pre-declared bank, its own forgetting is
  only capacity-induced (RG Thm 3(a)).

**(c) Answer to §11's "doesn't stop changing" question.**
- **Yes:** growth with exact per-version statistics is zero-forgetting (b1) and keeps acquiring at a fresh learner's
  level (b2), for every capability that is *selected correctly*.
- The end-to-end, label-free gap is exactly the selection error (b3). That error is information-bounded and growth
  does not reduce it.
- Backward transfer through new features is impossible archive-free (a).

**(d) The state bounds the unidentified backward-transfer evidence.** This replaces RD-4(c).
- Setting: g is a block born after the old data; T is the least-squares map of g on τ over the old data; e = g − Tᵀτ.
- For every old class c,

  h_cᵀ E⁻¹ h_c ≤ RSS_c,  where h_c = Σ_old e·y_c, E = Σ_old e eᵀ, RSS_c = n_c − b_cᵀ S_τ⁻¹ b_c.

- RSS_c is computable from the state: it is the residual sum of squares of class c's indicator regressed on τ over the
  old data.
- The bound is attained when e ∝ the class-c residual.

*Proof.* Σ_old e τᵀ = 0 implies h_c = Σ e·r_c, where r_c = y_c − τᵀβ_c. Then apply matrix Cauchy-Schwarz:
(Σer)ᵀ(Σeeᵀ)⁻¹(Σer) ≤ Σr². ∎

*Reading.* An old class the old features already fit (RSS_c ≈ 0) can gain nothing from new features. The "price of no
archive" for class c is at most √(E·RSS_c) per feature direction. When T is fitted on *current* data, as `rdlib`
does, e must first be re-residualised on the old data, which adds the extrapolation term K-RD identified.

### 3.3 Numerical check (`runs/t3_growth.json`)

**Setup.** Split CIFAR-100, seed 0, 10 tasks × 10 classes, class-incremental, over frozen CLIP ViT-B/32 features (h).
Training split only; evaluation on the lab's validation split. Blocks are 256 wide. Exact ridge heads with λ = 10⁻³·n.

| arm | (E) | (G) | (B) | head vs batch ridge | class-IL final | avg forgetting | task-IL plasticity vs fresh | run |
|---|---|---|---|---|---|---|---|---|
| P: pre-declared random bank (10 × 256, tracked from t = 0) | ✓ | — | ✓ | 1.1e-10 | 0.777 | 0.084 | 0.991 | 76a14b0d8817 |
| G0: grown random blocks, zero-padded statistics | ✗ | ✓ | ✓ | 0.71 | 0.149 | 0.882 | 0.987 | 6491c3e75650 |
| GL: grown random blocks, linN transport | ≈ | ✓ | ✓ | 0.66 | 0.624 | 0.288 | 0.984 | 1e17c3afa276 |
| LL: grown **learned** blocks, linN transport | ≈ | ✓ | ✓ | — | 0.593 | 0.342 | 0.992 | 4b6df4f7edca |
| LA: grown learned blocks + **latent archive** of h (45k × 512 floats) | ✓ | ✓ | ✓ | 2.2e-11 | 0.781 | 0.076 | 0.994 | 179201491879 |
| V_sel: versioned readouts, label-free selection by P | ✓ per version | ✓ | — | — | 0.780 | 0.084 | 1.001 | a8d5db1782dc |
| V_oracle: versioned readouts, oracle task id | ✓ | ✓ | — | 10/10 readouts bitwise retained | **0.956** | **0** | 1.001 | fbc6acc5defe |

Readings:
1. **The trilemma's cost.**
   - Archive-free transport of grown blocks loses **0.15 (random) and 0.18 (learned)** against pre-declaration or the
     archive.
   - Zero-padding collapses (FT Thm 7.1 at scale).
   - This reproduces K-RD's pixel-CIFAR ordering (pre-declared 0.4035 > grown + linN 0.311) on a second
     representation.
2. **The value of learning features, given complete statistics,** is +0.004 (LA vs P). On a strong frozen
   representation, learned blocks barely beat random ones. This is consistent with the killer baseline.
3. **Versioning delivers (b).**
   - Every version is bitwise retained. Plasticity is 1.00. Oracle-selected accuracy per task is 0.88-0.98, identical
     at birth and at the end, and tracks the fresh learner (0.89-0.98).
   - **The 0.176 gap between oracle and label-free selection is entirely task identification.** On this stream that is
     the open problem; retention and acquisition are solved by construction.

---

## 4. Impossibility ledger: what each result needs, and whether growth or context escapes it

| result | statement | assumptions it needs | growth escapes? | context escapes? |
|---|---|---|---|---|
| protected-rank counting; FT Prop 3.5, Thm 3.3(a); CONSOLIDATED_REVIEW #8 | exact protection in fixed capacity consumes plasticity; layer 1 saturates after d₀+1 inputs | **fixed** parameter or feature count; linear protection constraints on shared weights | **yes**: FT Thm 3.3(b) (minimal expansion = rank of the unexplained residual) | n/a |
| FT Thm 5.2, 5.3, Prop 5.4; RG Thm 3(d) E2 | fixed d features or P parameters cannot fit more than d generic targets without interference | fixed d / P | **yes** | n/a |
| anterograde interference (Shan, Li & Sompolinsky 2026; CONSOLIDATED_REVIEW #8) | zero forgetting with diverging new-task error | fixed width, weight-perturbation penalty, N → ∞ replica limit [THM-src] | UNPROVEN (plausibly yes) | n/a |
| FT Thm 2.8 | analytic nets cannot preserve an open region and change anything | analytic activations; exact preservation on an open set | no | no; escaped by non-analytic gating (FT Prop 2.9) |
| RG Thm 2 / F-R-1 | null-space protection is exact on samples, not on functions | protection by stored samples | no | no; escaped by region or closure protection |
| RG Thm 4(e), RI Thm R1/Cor R1.3 | same input, different target: retention and plasticity conflict | single-input inference with no distinguishing context; regimes indistinguishable | **no** | **yes** (enlarge the input) |
| RI Q3, Q3.1, Q4, Q6 | misrouting ≥ ½e^{−W·KL} per switch, linear in the number of shifts | finite information per window | no | partly (longer windows, exploration: Lemma Q2(iv)) |
| **H-T1** (Prop. 3) | certified label-free retention leaves ≥ 1 − β\*(ε) of new inputs to the old function | A1-A3 | **no** | **yes** (context window: BC^W); statistical certificates; compatible regimes |
| FT Thm 7.3 | exact backfill of *arbitrary* future features needs the archive | unrestricted future feature class; exactness | no | no; escaped by restricting future features (Thm 7.5; RD-3) |
| RD-2 / H-T3(a) | archive-free exact learners have a hypothesis class fixed at t = 0; no BWT through grown features | archive-free; exactness; genuinely new features | no | no; escaped by a latent archive below a frozen level (RD-3) or approximation |
| FT Thm 5.1 | finite persistent state cannot retain unboundedly many independent facts | bounded state | **yes** (state growth) | n/a |
| FT Thm 5.6 | preservation vs revision under contradiction | conflicting truths on the same input | no | yes (validity / context) |
| FT Prop 4.5 | logistic loss has no fixed-size exact summary | non-quadratic loss, exactness | no | no; quadratic surrogates or an archive |
| **H-T2(a, d)** | composite error ≤ the closure's own-error sum; the evidence gate starves deep tasks | immutable imperfect units; evidence-gated admission | no | no; versioned re-fits with data, depth-allocated admission |
| H-I1-2 (utility problem) | stored units dilute the prior; old abilities become unreachable within budget | fixed search budget; prior mass not tracking reuse | no (growth causes it) | no; mixture with the birth prior (OOPS factor-2 guard, I1 §1.5) |
| RG Prop 5, FT Prop 5.8 | 12 nines cannot be certified empirically | empirical certification | n/a | n/a; by-construction proofs only |

Summary of the ledger. Every capacity-type impossibility (rows 1-3 and 11) assumes a fixed size and is escaped by
growth. The impossibilities that bind expandable designs are:
- information ones: R1/Q-bounds and H-T1, about *selection*;
- statistical-completeness ones: FT 7.3, RD-2 and H-T3(a), about *backward transfer without an archive*;
- library ones: H-T2 and H-I1-2, about *acquisition at depth and accessibility*.

None of them forbids "zero irreversible destructive forgetting + persistent acquisition". Each fixes which mechanism
must pay for it:
- a selector, which needs information, i.e. context or separable regimes;
- an archive, for backward transfer;
- an admission budget allocated over depth, for libraries.
