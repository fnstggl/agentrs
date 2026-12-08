# Retention guarantees for protected computations (RET-G)

Team RET-G, 2026-12-08. Scope: DIRECTIVE Part 3 ("12-nines retention", question 10), Part 1 §7 ("formal retention
invariant for immutable pathways"), §16 ("prove that the learning is parametric"), §17 (acceptance criteria).
Artefacts: `src/clr/verify.py` (verifier, ParamDiff), `tests/test_verify.py` (20 tests, all pass),
`results/retention/` (`DETERMINISM.md`, `determinism.json`, `examples.json` and the two scripts that produce them).
Tags follow README.md. Unverified literature is not cited. `[CODE]` references are to the untracked research tree
on top of commit `c8db8c48a` (files are identified by the sha256 prefix the verifier records).

## 0. Summary

| # | statement | status |
|---|---|---|
| Thm 1 | immutable dependency closure + deterministic evaluation ⇒ bit-identical outputs on the **whole** domain, for an unbounded number of later updates | [THM-ours], proof §3.1; preconditions checked by `RetentionVerifier` |
| Cor 1.1 | retention invariant for immutable pathways: write-set(learning operator) ∩ closure(P) = ∅ | [THM-ours] |
| Lemma Z | IEEE-754: changing finite weights that multiply exact zeros changes no non-zero intermediate value of a fixed-order program | [THM-ours], §3.2; [EMP-ours] E4, E5 |
| Thm 2 | layer-wise null-space updates preserve outputs on protected samples in exact arithmetic; in floating point only to tolerance (dense) or bitwise (support-disjoint) | [THM-ours] + [EMP-ours] E5 |
| Thm 3 | exact analytic (ridge) learners retain the joint objective, **not** per-task outputs or scores; exact output retention iff Z₁A'⁻¹Z₂ᵀ = 0 | [THM-ours] + counterexamples [EMP-ours] E1–E4 |
| Thm 4 | a frozen module is retained end-to-end only if its routing decisions on the protected domain are protected; refinement routing achieves this on a whole region at a stated plasticity cost; softmax gating is never exactly retentive in exact arithmetic | [THM-ours] + [EMP-ours] E6, E7, test |
| Prop 5 | 12 nines cannot be established from benchmark accuracy (n ≈ 3/p independent trials per state; trials are not independent) | [THM-ours] (elementary), numbers in E0 |
| §6 | the honest claim: "zero retention failures *by construction* under conditions C1–C7"; a numeric 10⁻¹² is a hardware-reliability claim the lab cannot currently substantiate | — |

---

## 1. Definitions

### 1.1 Computations, state, environment

A deployed model is a program Π executed on a machine. Its result on input x is

  y = Π(σ, x; E),

where σ is the *persistent state* (parameters, buffers, normalisation statistics, feature-map weights, encoder
versions, routing tables, expert registry, configuration) and E is the *numerical environment*: the binary code of
every library on the path (BLAS/LAPACK build and version, framework version), the instruction-set code path actually
dispatched (e.g. OpenBLAS `SkylakeX` vs `Haswell` kernels, MKL CNR branch, ATen `AVX512` vs `AVX2`), thread counts,
floating-point control state (rounding mode, flush-to-zero / denormals-are-zero), dtype, and the *evaluation
protocol* (which other inputs share the batch, batch size, device). Everything in E can change the bits of y: §4 and
`results/retention/DETERMINISM.md` measure each of these on this machine [EMP-ours].

### 1.2 Protected computation

**Definition 1 (protected computation).** P = (id, F, D, X, Y₀, Cl(P), ρ) where
- **id**: stable function identifier (name + version) and an importable reference to the evaluation function
  (`fn_ref` in the verifier);
- **F = F_σ**: the function x ↦ Π(σ, x; E) restricted to the outputs the capability uses;
- **D**: the *input domain* the guarantee is about (possibly infinite: "all inputs the frozen router accepts",
  "all x with x_j = 0 for j ∉ J", a vocabulary, a region of state space). D must be stated; "the capability" without
  D is not a checkable object;
- **X ⊂ D**: a finite *probe set* used for verification (a witness, never the object of the guarantee);
- **Y₀ = F_{σ₀}(X)**: reference outputs as bit patterns (stored with per-probe sha256 digests);
- **Cl(P)** (*dependency closure*): a set of state components and environment components such that
  for all states σ, σ' and environments E, E': σ|Cl = σ'|Cl and E|Cl = E'|Cl ⇒ Π(σ, x; E) = Π(σ', x; E') bitwise
  for all x ∈ D. Equivalently: nothing outside Cl(P) can *interfere* with F on D (a non-interference condition).
  In practice Cl(P) contains: the parameters F reads on D (at tensor or slice level), preprocessing code and
  constants, normalisation statistics, the encoder version and its parameters, the routing/selection state *as far
  as it determines decisions on D*, action semantics, the evaluation protocol (batch composition!) and E;
- **ρ**: the retention criterion (Def. 2).

The semantic closure is generally not computable; the verifier uses a *syntactic over-approximation* (hashes of the
state-dict leaves the computation reads, source files of the code, declared extra dependencies, the environment
fingerprint). Over-approximation is sound (it may raise false alarms, never miss a change *inside* what is declared);
*under*-declaration is the most important residual risk and is what the probe check is for (§3.1, verdict
`VIOLATION_WITH_UNCHANGED_CLOSURE`).

### 1.3 Retention failure

**Definition 2 (retention failure of P at time t on input x ∈ D).**
- (a) *bitwise*: bits(F_t(x)) ≠ bits(F_{t₀}(x)) (variant: modulo the sign of zero and NaN payloads, "value failure");
- (b) *tolerance*: d(F_t(x), F_{t₀}(x)) > ε for a declared metric (abs, rel or ulp) and ε;
- (c) *decision*: δ(F_t(x)) ≠ δ(F_{t₀}(x)) for the downstream decision δ (argmax class, selected action, side of a
  threshold).
(a) is the strictest criterion: absence of bitwise failure implies absence of tolerance failure for every ε ≥ 0,
and a tolerance bound ε (in the metric of the decision scores) implies absence of decision failure on every x whose
decision margin exceeds 2ε (trivial, [THM-ours]). The converse implications do not hold.

**Definition 3 (capability failure).** A capability C = (P, score s, distribution μ_C on D, slack δ) fails at t if
s(F_t; μ_C) < s(F_{t₀}; μ_C) − δ. Capability retention and per-query retention are logically independent:
E3 (§3.3) has 0 of 128 probe outputs bitwise retained after one more task while the task score does not drop
(R² 0.99394 → 0.99385 after 11 more tasks) [EMP-ours]; conversely an output can be retained exactly while it is wrong
and *should* be revised (DIRECTIVE §5: "do not confuse preserving old knowledge with preserving incorrect
predictions").

**Definition 4 (retention rates).**
- per-query rate under an operating distribution μ on D over a horizon of updates H:
  ρ_μ(H) = P_{x∼μ}[ ∀t ∈ H: no retention failure of P at (t, x) ];
- uniform (worst-case) retention: ρ_∞(H) = 1 iff the failure set ⋃_{t∈H} {x ∈ D : failure at (t, x)} is empty;
- per-capability rate over a set of capabilities: fraction of capabilities without capability failure.
"12 nines" = ρ_μ(H) ≥ 1 − 10⁻¹². A claim without (failure definition, D, μ, H, operating conditions) is not a claim.
Retention is measured against the model's *own* earlier outputs, not against ground truth: "99.9% accuracy" says
nothing about retention.

---

## 2. Why 12 nines cannot come from benchmark accuracy (Prop. 5)

**Zero-failure bound** [THM-ours, elementary]. If n independent queries x_i ∼ μ all succeed, the exact one-sided
(1−α) upper confidence bound on the failure probability p solves (1−p)ⁿ = α, i.e. p_u = 1 − α^{1/n} ≈ ln(1/α)/n.
For α = 0.05, ln(1/α) = 2.996 ("rule of three"). Required n (computed in `retention_examples.py`, E0):

| claimed p | n at 95% | n at 99% | at 10⁶ queries/s | at 10⁹ queries/s |
|---|---|---|---|---|
| 10⁻³ | 2,995 | 4,603 | — | — |
| 10⁻⁶ | 2.996·10⁶ | 4.61·10⁶ | 3 s | — |
| 10⁻⁷ (7 nines) | 2.996·10⁷ | 4.61·10⁷ | 30 s | — |
| 10⁻⁹ | 2.996·10⁹ | 4.61·10⁹ | 50 min | 3 s |
| 10⁻¹² (12 nines) | **2.996·10¹²** | 4.61·10¹² | **34.7 days** | 50 min |

and these are *independent* trials **per model state**. That last condition fails in every realistic way:

1. **Determinism: repeats are worthless.** With fixed state and environment, F_t(x) is a deterministic function of
   x; re-evaluating the same x is perfectly correlated. Only *distinct* inputs count. A benchmark with N distinct
   inputs can never certify better than p_u ≈ 3/N: N = 10⁴ → 3.0·10⁻⁴ (3.5 nines), N = 10⁶ → 3.0·10⁻⁶ (5.5 nines)
   (E0 `finite_benchmark`). 12 nines need ≈ 3·10¹² *distinct* inputs drawn from μ.
2. **Every update is a new experiment.** The failure set depends on t. A claim over a horizon of H updates needs the
   bound for the union of failure sets; by the union bound, H = 10⁶ updates at total 10⁻¹² needs ≈ 10⁻¹⁸ per update,
   i.e. ≈ 3·10¹⁸ trials per update — impossible.
3. **Test distribution ≠ operating distribution.** The trials are iid only conditionally on the (once-sampled) test
   set; the bound is about the test distribution, not the operating μ, and benchmark reuse for model selection makes
   it optimistic.
4. **Clustering.** Failures of continuous functions occur on regions (near decision boundaries, a re-routed region of
   a router — E6 re-routes 39.5% of task-1 inputs at once). Correlated probes (augmentations, frames of one episode,
   several queries per episode) inflate the variance: with cluster size m and intra-cluster correlation ICC, the
   required n is multiplied by the design effect 1 + (m−1)·ICC (m = 100, ICC = 0.1: ×10.9 → 3.3·10¹³ queries for
   10⁻¹², E0 `clustered`).
5. **Common-mode causes dominate.** The failure probability is a mixture over root causes
   P(fail) = Σ_k P(cause k)·P(fail | cause k), and the causes that matter act on *all* inputs at once: changing
   OPENBLAS/OMP threads from 1 to 2 changed the bits of 1,276 of 1,280 AnalyticLearner probe outputs
   (`determinism.json` → `fresh_process_verifier`) [EMP-ours]; a weight update in a shared layer moves every output
   (E5 `unconstrained_sgd`). Zero observed failures in one environment says nothing about P(environment change).

**Conclusion.** A retention rate of 1 − 10⁻¹² cannot be measured; it can only be *derived*: a universal statement
("for all x ∈ D, for all t") proved from premises that are (i) finitely checkable — hash equality of a closure,
disjointness of write sets — and (ii) checked at run time, plus a separate, honest model of the probability that the
premises are violated (hardware faults, environment drift, undeclared dependencies). This is what §3–§6 do.

---

## 3. Retention theorems

### 3.1 Theorem 1 (closure invariance)

**Assumption A-DET(E).** Π is a deterministic function of (σ|Cl, x, E|Cl): the machine executes the program
correctly, every floating-point operation is a deterministic function of its operands and of the FP control state
in E, and the *order* of operations (reduction trees, kernel blocking, code path) is a deterministic function of
E|Cl and of shapes (not of timing or of values outside Cl).

**Theorem 1** [THM-ours]. Let P be protected at t₀ with closure Cl(P). If A-DET holds and σ_t|Cl = σ_{t₀}|Cl and
E_t|Cl = E_{t₀}|Cl (bitwise), then F_t(x) = F_{t₀}(x) bitwise for every x ∈ D — in particular for inputs that were
never probed — and this holds for every t ≥ t₀ irrespective of how many updates happened elsewhere.

*Proof.* By A-DET, F_t(x) = Π(σ_t|Cl, x, E_t|Cl) = Π(σ_{t₀}|Cl, x, E_{t₀}|Cl) = F_{t₀}(x). The statement at time t
does not depend on the history between t₀ and t, so it holds for an unbounded horizon (no accumulation). ∎

The content is not in the (trivial) proof but in what it changes: the retention question for infinitely many inputs
reduces to (i) an equality check of finitely many hashes and (ii) an environment assumption. Verification costs
O(|Cl(P)|) hashing, independent of |D|.

**Corollary 1.1 (retention invariant for immutable pathways, DIRECTIVE §7)** [THM-ours]. Let U be the set of
learning operators of a system (optimiser steps, analytic updates, router re-fits, module insertion, recycling,
consolidation, merging) and W(u) the set of state components u may write. If for every protected P and every u ∈ U

  INV: W(u) ∩ Cl(P) = ∅,

then no sequence of operations from U can cause a retention failure of any protected computation under A-DET.
INV is a *static* property of the code/optimiser configuration (checkable before any data is seen) and a *dynamic*
property checkable by hashes after every update (`GuardedLearner`). It is preserved under composition and under
insertion of new modules provided the insertion does not alter what P reads on D — which is exactly where routing
enters (Thm 4).

**Corollary 1.2 (persistence across restarts, DIRECTIVE §16)** [THM-ours]. If serialisation is a bit-exact
bijection on Cl(P) (verified by digests at load) and the fresh process has the same E|Cl, Theorem 1 applies to the
reloaded model. `save_state` stores raw bytes with per-array sha256 + zip CRC32 + a whole-file sha256; `load_state`
refuses corrupted files (test: one flipped bit in the payload is caught by each of the three layers).

**Corollary 1.3 (plasticity is not forbidden).** Learning remains possible exactly in the complement of
⋃_P Cl(P). An architecture "passes" retention trivially by freezing everything (DIRECTIVE §10); Theorem 1 makes the
trade explicit: the free capacity is the state outside the union of closures. Finer closures (slices instead of
whole tensors, e.g. embedding rows actually read on D) leave more capacity free.

**What the verifier does with Theorem 1.** For each protected computation it records the closure hashes and the
probe outputs and reports four verdicts: premises unchanged + probes bitwise → `RETAINED`; premises changed + probes
unchanged → `RETAINED_ON_PROBES_ONLY` (no guarantee off the probes); premises unchanged + probes changed →
`VIOLATION_WITH_UNCHANGED_CLOSURE` (A-DET broken or closure under-declared: a bug, nondeterminism or a hardware fault);
premises changed + probes changed → `FAIL`, with the list of changed dependencies (tensor keys, source files,
environment keys). The probe check therefore *tests the assumptions of the theorem*, it does not replace it.

### 3.2 Lemma Z (exact zeros) and Theorem 2 (layer-wise null-space updates)

**Lemma Z** [THM-ours, from IEEE-754 semantics]. In binary floating point with round-to-nearest: for finite w,
w ⊗ (±0) is a zero; s ⊕ (±0) = s for s ≠ 0; and fma(w, ±0, s) = s ⊕ (±0). Hence in a program whose operation order
does not depend on values (A-DET), replacing *finite* parameters that only ever multiply exact zeros on the
protected inputs leaves every non-zero intermediate value unchanged; zero intermediates may flip sign
(−0 ⊕ +0 = +0). For programs built from +, −, ×, fma, max/min and functions continuous at 0 (exp, tanh, cos, GELU),
outputs are value-identical, and bit-identical up to the sign of exact-zero outputs. Excluded: non-finite new
parameters (inf ⊗ 0 = NaN), division by zero results, sign-sensitive functions (copysign, atan2), and kernels whose
operation order depends on values.

**Setting for Thm 2.** Network h₀ = x, a_l = W̃_l h̃_{l−1} (bias absorbed, h̃ = [h; 1]), h_l = φ_l(a_l), l = 1..L.
Protected samples X_P = {x_1..x_m}; H̃_{l−1} = matrix of h̃_{l−1}(x_i) under the current parameters.

**Theorem 2** [THM-ours]. (a) *Exact arithmetic.* If an update satisfies ΔW̃_l H̃_{l−1} = 0 for all l, all hidden
states and outputs on X_P are unchanged. More generally they are unchanged on
D^lin = {x : h̃_{l−1}(x) ∈ span H̃_{l−1} for all l} (evaluated under the old network, consistent by induction). For
l = 1 this is a linear subspace of inputs; for l ≥ 2 the condition is on non-linear features, so D^lin is in general a
lower-dimensional set, never an open set unless span H̃_{l−1} is the whole space — in which case ΔW̃_l = 0 (that
layer is saturated). The free dimension at layer l is d_l·(d_{l−1} + 1 − rank H̃_{l−1}).
*Proof.* Induction on l: h₀ unchanged; if h̃_{l−1}(x) is unchanged and lies in span H̃_{l−1}, then
(W̃_l + ΔW̃_l) h̃_{l−1}(x) = W̃_l h̃_{l−1}(x). ∎
(b) *Sequential protection.* Protected sets accumulate: protecting X₁ then X₂ requires ΔW̃_l [H̃¹_{l−1}, H̃²_{l−1}] = 0;
by (a) the stored H̃¹ stays valid (no representation drift on protected samples), so the constraint set is exact.
(c) *The constraint is on the final parameter displacement.* Projecting the gradient and then applying Adam
(per-coordinate scaling) or weight decay leaves the null space. E5 [EMP-ours]: projected gradient + Adam drives the
new-task loss to 3.9·10⁻¹⁰ while moving the protected outputs by up to 1.30 (FAIL); projecting the Adam displacement
instead reaches new-task loss 1.1·10⁻⁹ with protected drift ≤ 4.3·10⁻¹⁵ after 200 steps (DIRECTIVE §8's warning,
confirmed).
(d) *Floating point, dense null space: tolerance only.* fl(W + ΔW) rounds every changed entry, the projector is
computed with rounding error, and changed weights change rounding inside every dot product; so outputs move by
O(u·Σ|W||h|) per update and the error *accumulates*. E5: dense projected updates give 0/12 probes bitwise, max drift
3.6·10⁻¹⁶ after 1 step, 2.1·10⁻¹⁵ after 200 steps [EMP-ours]. Dense null-space learning is "exact" only in exact
arithmetic; in IEEE arithmetic it is a tolerance guarantee with a growing bound.
(e) *Support-disjoint updates are bitwise exact.* If ΔW̃_l is non-zero only in columns whose input coordinate is an
exact zero on every protected sample (unused input dimensions, ReLU units dead on all protected inputs, inactive
sparse codes) and new values are finite, Lemma Z gives bit-identical outputs (up to signed zero) for any number of
updates. E5: 12/12 probes bitwise after 200 support-disjoint steps; test `test_thm2_...` [EMP-ours]. Price: much less
plasticity (new-task loss 1.087 → 0.893 vs 0.435 for the dense projection in the same 200 steps).

Consequences for architecture teams [HYP]: bitwise-exact protected learning *inside* a shared network requires
*exact zeros* — sparse, gated or compactly supported representations — or exact (integer / fixed-point / rational)
arithmetic, in which ΔW H = 0 can hold exactly for dense null spaces too. Dense projection methods (OWM, GPM-style,
null-space ICL layers) should be reported as tolerance guarantees with a measured drift curve.

### 3.3 Theorem 3 (exact analytic learners: what is and is not retained)

Setting: fixed feature map z = φ(x), ridge objective J_n(W) = Σ_{i≤n} ‖y_i − Wᵀz_i‖² + λ‖W‖²,
A_n = λI + Σ z zᵀ, B_n = Σ z yᵀ, W_n = A_n⁻¹ B_n (`clr.analytic.AnalyticLearner`).

**Theorem 3** [THM-ours; (a) is the standard sufficient-statistic argument].
(a) *Joint equivalence.* After any partition and order of the data into batches, the incremental W_n equals the
joint ridge solution on all data (exact arithmetic). Nothing about the past that the ridge objective can use is
lost: the learner *is* the joint learner. Numerically (this machine): incremental vs joint QR ≤ 7.3·10⁻¹⁵, reversed
task order ≤ 9.3·10⁻¹⁵, batch size 1 vs per-task batches ≤ 2.3·10⁻¹⁴ (cond A = 933) — never bitwise
(`determinism.json` → `analytic_numerics`) [EMP-ours].
(b) *Output change.* Adding data (Z₂, Y₂): W' − W = A'⁻¹ Z₂ᵀ (Y₂ − Z₂ W) and, for old inputs Z₁,
Z₁ W' − Z₁ W = Z₁ A'⁻¹ Z₂ᵀ R₂ with R₂ the residual of the new data under the old model. Old outputs are retained for
*all* possible new targets iff Z₁ A'⁻¹ Z₂ᵀ = 0.
*Proof.* A'W' = B + Z₂ᵀY₂ and A'W = AW + Z₂ᵀZ₂W = B + Z₂ᵀZ₂W; subtract. ∎
(c) *Disjoint supports.* If the coordinates used by old inputs (I) and new inputs (J) are disjoint and no
historical sample uses both, A' is block-diagonal on (I, J), so Z₁ A'⁻¹ Z₂ᵀ = 0: exact retention. In floating
point the Cholesky factor's (I, J) block consists of exact zeros and Lemma Z applies: E4 and
`test_prop3c_...` find 100/100 probes bitwise retained after 5 further disjoint tasks; **one shared constant (bias)
feature** breaks the block structure and 0/100 are retained (max change 12.2) [EMP-ours].
(d) *Joint equivalence ≠ per-task retention when capacity is shared* — counterexamples [EMP-ours, E1–E3]:
- E1 (incompatible tasks): x ∈ [1, 2], task 1 y = x, task 2 y = −x. The learner equals joint ridge
  (‖W − W_joint‖ = 1.7·10⁻¹⁶) and task-1 R² falls from 0.99999 to −26.1. This forgetting is *necessary*: no function
  of x fits both; only added context (an input that distinguishes the tasks) can resolve it.
- E2 (compatible facts, finite capacity): random facts, 65 linear features, 8 facts per task. Task-0 R² is 1.000
  until ~65 facts are stored, then 0.687 (80 facts), 0.348 (104), 0.195 (152) — identical to joint ridge at every
  step (≤ 2.9·10⁻¹⁵). Joint training itself "forgets" once capacity is exceeded.
- E3 (realisable shared map): one global linear map, noisy samples from disjoint input subspaces. After every
  further task 0/128 task-0 outputs are bitwise retained (max change up to 0.024), while R² stays at 0.9938–0.9939:
  the outputs *should* move (they move toward the truth), the capability is retained.
So for analytic learners the right guarantee is *objective-level* (equality with joint training, numerically to
~10⁻¹⁴ here) plus bitwise retention of whatever is frozen (e.g. a materialised readout of a finished module), not
output-level retention of a shared readout. Practical corollary: a frozen analytic module should store its readout W
itself; re-deriving W from (S, B) at load time puts a thread-count-sensitive LAPACK solve into the closure
(`determinism.json`: `an_eval_saved_state` vs `an_eval_materialized_W`) [EMP-ours]. Peng, Giampouras & Vidal, "The Ideal Continual Learner: An Agent That
Never Forgets", ICML 2023 (PMLR 202:27585–27610; abstract fetched) describe ICL as "guaranteed to avoid catastrophic
forgetting by construction" [PR]; in the terms above that is a guarantee about solution sets/objectives, i.e. of
type 3(a), not output-bit retention [HYP — the ICL team should confirm against the paper's proofs; we read only the
abstract].

### 3.4 Theorem 4 (routing)

Model: hard routing f(x) = m_{r(x)}(x; θ_{r(x)}) with router r(·; φ), or soft gating
f(x) = Σ_k g_k(x; φ) m_k(x; θ_k).

**Theorem 4** [THM-ours]. Let P protect f on D.
(a) *Sufficiency.* If every θ_k with k ∈ r(D) is immutable and r'(x) = r(x) for all x ∈ D (hard routing), then
f' = f on D bitwise (Thm 1 with the router's decisions on D in Cl(P)).
(b) *Necessity (for a guarantee).* If r'(x) = j ≠ k = r(x) for some x ∈ D, retention at x holds only if
m_j(x) = m_k(x) — a coincidence for a generic new module. A bit-frozen module is therefore *not* retained end-to-end
when the router is outside the closure (DIRECTIVE §7: "a frozen module does not constitute exact behavioural retention
if another component can ... prevent it from being selected"). Test `test_thm4_...`: expert 0 bitwise identical
(ParamDiff: identical; `expert0` → RETAINED), end-to-end output on task-1 probes FAIL with the changed dependency
named `extra:router`. E6: re-fitting a nearest-centroid router after one new task re-routes 39.5% / 30.8% / 15.6% /
2.5% / 0.02% of task-1 inputs at mean separations 0.5 / 1 / 2 / 4 / 8 (d = 8) [EMP-ours].
(c) *Soft gating.* In exact arithmetic, adding an expert with logit ℓ_new multiplies every old gate by
Z/(Z + e^{ℓ_new}) < 1: never exactly retentive. In floating point the old gates are bit-identical iff
e^{ℓ_new − ℓ_max} falls below half an ulp of the normaliser: gap ≲ −36.7 (float64) or −16.6 (float32). E7
[EMP-ours]: float64 differs at gap −30 (520 ulp), identical at −37; float32 differs at −10, identical at −20.
Retentive soft gating therefore needs exact zeros (top-k / masking) or a provable logit gap on D.
(d) *Refinement routing (construction).* Let r_old: X → {1..K} ∪ {⊥} be frozen with acceptance region
A = {x : r_old(x) ≠ ⊥}, and define r_new(x) = r_old(x) if x ∈ A, else ρ(x) for any new (learned) router ρ. With
frozen old experts, f_new = f_old on all of A — a region, not a probe set. Test: bitwise on all accepted probes.
Cost (E6): with a 99th-percentile acceptance radius, 0.6–1.0% of task-1 inputs fall outside A (unprotected) and new
task inputs inside A are captured by old experts forever: 99.1% / 97.0% / 91.0% / 40.6% / 0% of task-2 inputs at the
five separations [EMP-ours].
(e) *Impossibility (pigeonhole)* [THM-ours]. If a new task requires a different output at some x ∈ D (same input,
different target, no distinguishing context), any system that retains P fails the new task at x. Retention and
plasticity conflict exactly on overlapping supports; the only exits are context (enlarging the input so the tasks are
distinguishable — then D must be stated over the enlarged input) or a deliberate, logged *revision*
(`RetentionVerifier.unprotect`).

---

## 4. Residual failure sources (what can still break a "guaranteed" computation)

| source | mechanism | measured / cited magnitude | detected by | mitigation |
|---|---|---|---|---|
| DRAM bit flips | corruption of the closure at rest in memory | fleet: 25,000–70,000 errors per 10⁹ device-hours per Mbit, >8% of DIMMs affected per year, dominated by hard errors (Schroeder, Pinheiro, Weber, *DRAM Errors in the Wild*, SIGMETRICS/Performance 2009) [PR]. This machine: ECC SECDED, 22 corrected / 0 uncorrected errors in 214.4 days on 512 GiB, all 22 on 1 of 16 DIMMs (≈1 error per 10⁹ h per Mbit machine-wide, EDAC counters) [EMP-ours] | ECC (corrects 1 bit/word), closure hashes at load / before use | ECC is a precondition; re-hash Cl(P) periodically; replicas |
| silent CPU computation errors | "mercurial" cores produce wrong results without crashing | "on the order of a few mercurial cores per several thousand machines" (Hochschild et al., *Cores that don't count*, HotOS 2021) [PR]; "hundreds of CPUs" detected in "hundreds of thousands of machines" (Dixit et al., *Silent Data Corruptions at Scale*, arXiv:2102.11245, 2021) [PP]. Per-query rates are workload-dependent and unpublished | **not** by hashes; partially by probe replay; reliably only by redundant execution | dual execution on different cores (detect), triple (correct) |
| library / BLAS version change | different kernels, reduction orders | torch(MKL) vs numpy(OpenBLAS) on the same float64 gemm: not bitwise, up to 1.3·10⁶ ulp on near-cancelling entries; scipy `cho_solve` vs `numpy.linalg.solve`: ≤1,799 ulp [EMP-ours]. PyTorch documentation: "Completely reproducible results are not guaranteed across PyTorch releases, individual commits, or different platforms" [EMP-src, docs.pytorch.org notes/randomness, fetched] | env fingerprint (versions, BLAS build) | pin versions; containerise; or move to tolerance/decision retention |
| CPU instruction path / kernel selection | AVX-512 vs AVX2 kernels | OpenBLAS `OPENBLAS_CORETYPE=Haswell`: 1024² gemm bits change in 91% of entries (max 1.7·10⁻¹³ abs, f64); MKL `MKL_CBWR=AVX2/COMPATIBLE`: torch mm/linear/MLP and `exp` (1 ulp) change; `ATEN_CPU_CAPABILITY=avx2`: softmax changes (≤6 ulp); numpy SIMD dispatch without AVX-512 (`NPY_DISABLE_CPU_FEATURES`): `np.exp` changes in 4.6% of entries (1 ulp), `np.cos`/`np.tanh` do not [EMP-ours]. Intel's oneMKL guide conditions reproducibility on a fixed thread count, a selected code branch (MKL_CBWR) and (recommended) aligned arrays [EMP-src, oneMKL Developer Guide 2024.1 "Getting Started with Conditional Numerical Reproducibility", fetched] | env fingerprint (CPU flags, threadpool `architecture`, MKL_CBWR, ATen capability, numpy dispatch targets) | pin CPU class and code path (CNR branch) |
| thread count | parallel reductions split the summation | 1 vs 2 threads: ddot, LAPACK `potrf/potrs/gesv`, the AnalyticLearner statistic update (`Z.T @ Z`) and hence its state, a torch MLP and torch dot change bits; numpy/OpenBLAS gemm and gemv, numpy `sum`, torch `mm`/`sum`/`softmax`/`gelu` did not (here). AnalyticLearner predictions recomputed from (S, B) by a Cholesky solve change (1,276/1,280 probes, ≤6.1·10⁻¹⁵), predictions from a **materialised** readout W (eval = φ(x) @ W, no solve) are bit-identical across 1/2 threads, MKL branch, ATen ISA, numpy dispatch and FTZ — only the OpenBLAS kernel path changes them [EMP-ours] | env fingerprint (env vars + live threadpool sizes) | fix thread counts in the closure; freeze materialised readouts rather than re-solving at load |
| batch composition | m = 1 rows take a different kernel than blocked gemm | 0/256 rows bitwise equal between batched and single-row evaluation (numpy f64/f32, torch Linear and MLP); batch 256 vs 2×128: 256/256 equal [EMP-ours] | protocol hash (`batch_size`) | fix the evaluation protocol (or evaluate protected computations row-wise) |
| FP control flags set by another library | FTZ/DAZ makes subnormals zero | `torch.set_flush_denormal(True)` in the same process changed numpy's subnormal products (3/3) [EMP-ours] | env key `subnormals_preserved` | check flag before protected evaluation |
| dtype change | float64 → float32 evaluation | AnalyticLearner predictions differ by up to 1.6·10⁻⁶ abs (5.9·10⁻⁷ rel.) [EMP-ours] | dtype part of reference digest | dtype in closure |
| file corruption | storage / transfer errors | one flipped bit caught by each of: whole-file sha256, zip CRC32, per-array sha256 [EMP-ours, test] | `load_state` | fail closed; keep replicas |
| undeclared dependency | state read by F but not hashed (global flag, cache, env var, RNG, live reference) | example: `AnalyticLearner.state_dict()` returns live references to S, B ([CODE src/clr/analytic.py:170,275]) — a "before" snapshot taken without copying silently equals "after" | probe check → `VIOLATION_WITH_UNCHANGED_CLOSURE`; fresh-process verification | over-declare; verify in a fresh process; `snapshot_state` |
| regeneration from seeds | FeatureMap weights regenerated from a seed at load ([CODE src/clr/analytic.py:85-88]) | load refuses on hash mismatch (fail closed); stream stability of the RNG across numpy versions is an assumption we did not verify | content hash | store the weights themselves for protected computations |

What a hash *cannot* see: a fault during the computation itself (compute SDC), a fault in the window between hash
check and use, and a dependency nobody declared. These three are the true residual risk of a by-construction
guarantee.

---

## 5. Retention vs revision

A protected computation is retained even when it is wrong. Protection must be a *governed* state: entering it
requires validation (DIRECTIVE §11), leaving it (revision) is an explicit, logged act (`unprotect`), never a side
effect of learning. Theorem 4(e) shows when revision is unavoidable: an incompatible new requirement on the same
input without context.

---

## 6. What the lab can honestly claim

**Claim (conditional, by construction).** For a protected computation P with declared domain D and closure Cl(P):
under conditions C1–C7, no learning operation of the system can change F_P(x) for any x ∈ D, at any later time, by
a single bit. Forgetting of P is then *mathematically impossible*, not merely unlikely — and its residual
probability is not a property of the learning algorithm at all but of the hardware and of the completeness of the
declared closure.

- **C1 Closure completeness**: Cl(P) declares parameters (at tensor/slice level), preprocessing code and constants,
  normalisation statistics, encoder version and weights (stored, not regenerated), routing state as far as it
  decides D, action semantics, dtype and evaluation protocol (batch composition).
- **C2 Write-set disjointness (INV)**: every learning operator writes outside ⋃ Cl(P) — checked statically
  (optimiser parameter groups vs `param_keys`) and after every update (`GuardedLearner`, hash comparison).
- **C3 Pinned numerical environment**: same library binaries, same ISA code path (CPU class, MKL_CBWR /
  OPENBLAS_CORETYPE / ATen capability), same thread counts, FTZ/DAZ state, same batch protocol — recorded by
  `numerical_env()` and compared on every verification.
- **C4 Bit-exact persistence**: `save_state`/`load_state` with three checksum layers; fresh-process verification
  (`verify_fresh_process`) after every checkpoint.
- **C5 Hardware integrity**: ECC memory; closure hashes re-verified at load and periodically; for compute faults,
  redundant execution if a quantitative bound is required.
- **C6 Domain**: x ∈ D, and in routed systems the router's decisions on D are protected (Thm 4).
- **C7 Governance**: the protected function is still wanted; revisions are explicit.

**What is *not* claimed.** (i) A numeric "99.9999999999%". Under C1–C6 the per-query retention rate is
1 − P(C5 violated silently during that query) − P(C1 violated); the first is a hardware property for which public
data exists only at fleet level and per-query compute-error rates are unknown (§4), the second is a software
verification property that has no rate. A 10⁻¹² figure would require a hardware reliability model with redundancy
(e.g. dual execution makes a silent failure need two coincident identical faults) that the lab has not built or
validated. (ii) Retention across machines, thread counts or library versions: §4 shows bits change; across such
changes only tolerance or decision retention with a measured bound can be claimed. (iii) Retention for anything
that shares trainable state: analytic shared readouts (joint-equivalent, Thm 3), dense null-space updates (tolerance
with growing drift, Thm 2d), unprotected routers (Thm 4b), inputs outside D.

**What we measured on this machine** [EMP-ours, `results/retention/DETERMINISM.md`]: with E fixed, every one of the
tested computations (numpy/OpenBLAS, scipy/LAPACK, torch/MKL/ATen, AnalyticLearner training and prediction) was
bit-identical within a process (3 repeats) and across fresh processes (26 computations × 2 thread settings), and an
AnalyticLearner state survived save → fresh process → load bit-exactly (1,280/1,280 probes, verdict RETAINED). Every
variation of E we tried (thread count, OpenBLAS kernel path, MKL CNR branch, ATen ISA level, numpy SIMD dispatch,
FTZ set by torch, batch composition, library) changed the bits of at least one computation; in the fresh-process
verifier runs (thread count, OpenBLAS kernel path) the report named exactly the changed environment keys and no
spurious parameter/code change.

---

## 7. Verifier API (src/clr/verify.py)

```python
from clr.verify import (RetentionVerifier, Tolerance, GuardedLearner, param_diff, save_state, load_state,
                        snapshot_state, numerical_env, call_predict, call_module, call_route, dep_feature_map,
                        analytic_learner_from_state)
ver = RetentionVerifier()
ver.register(name, model, probes, fn=call_predict, batch_size=None, tolerance=None,      # None = bitwise
             param_keys=None,              # state-dict key prefixes read by fn (None = whole state)
             extra_deps={"fmap": dep_feature_map, "router": router_state_fn},
             code_files=(), domain="words describing D")
rep = ver.verify(model)                    # in-process; RetentionReport
rep.outputs_ok, rep.closure_ok; rep.check(name).verdict / .status / .n_bitwise_equal / .max_abs / .max_ulp
rep.check(name).dep_changes                # {"params": [changed keys], "env": ["KEY: old -> new"], "code": [files]}
save_state(model.state_dict(), "ckpt.npz") # no pickle; per-array sha256 + CRC32 + file sha256 sidecar
rep = ver.verify_fresh_process("ckpt.npz", analytic_learner_from_state,   # or "module:factory"
                               env={"OMP_NUM_THREADS": "1"}, extra_pythonpath=[...])
g = GuardedLearner(learner, ver, policy="rollback")   # verify after every observe; reject destructive updates
pd = param_diff(state_a, state_b)          # dicts, nn.Modules or saved paths; per-tensor n_changed/max_abs/ulp
print(pd.table())
ver.save(dir); RetentionVerifier.load(dir) # bundle with checksummed probes/references
```
CLI: `python -m clr.verify env | diff a.npz b.npz | check --bundle D --state S --factory mod:fn --out R`.

## 8. Open questions

- Exact arithmetic (integer / fixed-point / rational) for protected layers would make dense null-space updates
  bitwise-exact (Thm 2d) — cost and expressivity are unknown [HYP].
- Probe design: a coverage criterion (every expert, routing branch and code path exercised by ≥ 1 probe) to make the
  `VIOLATION_WITH_UNCHANGED_CLOSURE` alarm sensitive to under-declared closures [HYP].
- Cross-machine retention: certify decision retention via measured tolerance bounds and decision margins; collect
  bounds per (library, ISA) pair [PLANNED].
- A hardware reliability model (ECC + periodic re-hash + dual execution) that would turn §6's conditional claim into
  a numeric per-query bound [PLANNED; needs per-query SDC data we do not have].
