# A first-principles theory of forgetting, retention and capacity in continual learning

Theory team (mathematical foundations), CLR lab. Started 2026-12-08. Scope: DIRECTIVE Part 1 §5, the mathematical
parts of §6, §8, §9, Part 2 "mathematical foundations", and the retention/certification questions of Parts 3–4.

**How to read this document.** Every result has a number, a tag and (where meaningful) a numerical check:

* `[THM-ours]` — stated and proved here. Many are elementary or re-derivations of classical facts (Taylor's theorem,
  Sherman–Morrison, Fano, the identity theorem, Kalman filtering). We claim correctness, not novelty; where a result
  is classical but we did not fetch a primary source, we say "classical, not re-sourced" and give a full proof.
* `[THM-src]` — proved in a cited source that we fetched and read (at least the statement); see §11 for sources.
* `[EMP-ours]` — a number produced by a script in `theory/checks/` (raw output in `theory/checks/RESULTS.md`,
  re-run with `bash theory/checks/run_all.sh`; CPU lane 48–55/96–103, 1 thread per check, float64 unless stated).
  Numerical checks are evidence, never proofs. `[CODE file:line@version]` — read from code.
* `[HYP]` — conjecture / not proved.

Check ids are given as `⟦c05:C2.4a⟧` = script `c05_*.py`, check line `C2.4a`.

**Relation to other lab documents.** `theory/RETENTION_GUARANTEES.md` (RET-G team, written concurrently and
independently) proves a closure-invariance theorem (its Thm 1) and an exact layer-wise null-space theorem (its Thm 2)
that coincide in content with our Thm 2.3 and Thm 3.4, and reports matching measurements (Adam + projected gradient
drifts, final-displacement projection exact; batch composition changes bits; softmax gating never exactly retentive
under expansion). We treat the agreement of two independent derivations as a (weak) replication, not as confirmation by
review. `theory/ICL/` holds the ICL team's checks; we did not read or rely on them.

---------------------------------------------------------------------------------------------------------------------

## 0. Setting, notation, standing assumptions

* Model `f(x; θ)`, `θ ∈ ℝ^P`, outputs in `ℝ^k`. A *task* `i` is a distribution `D_i` over `(x, y)` (or, in RL, an MDP);
  its training set has inputs `X_i = (x_{i,1..n_i})`. Loss `L_i(θ) = E_{D_i} ℓ(f(x;θ), y)` or its empirical version.
* A *learner* is a map `(S_{t-1}, data_t) ↦ S_t` where `S_t` is the **entire persistent state**: parameters, optimizer
  state (moments, step counters), normalisation statistics, buffers, sufficient statistics, archives, routing tables.
  Counting only `θ` when reasoning about memory is a category error (§5.1).
* `J_i(θ) = ∂f(X_i;θ)/∂θ ∈ ℝ^{(n_i k)×P}` (stacked Jacobian on stored old inputs). `H_i = ∇²L_i`.
* For a linear-in-parameters model `f(x; W) = Wᵀφ(x)`, `W ∈ ℝ^{d×k}`; `Φ_i ∈ ℝ^{n_i×d}` stacks `φ(x)ᵀ`.
* `u` = unit roundoff (`2^-53` float64, `2^-24` float32). `κ(A)` = 2-norm condition number.

**Definition 0.1 (forgetting measures).** For task `i` learned at time `t_i` and current time `t ≥ t_i`:
(a) loss forgetting `F_i(t) = L_i(θ_t) − L_i(θ_{t_i})`;
(b) functional drift on a set `𝒳`: `Δ_i(t; 𝒳) = sup_{x∈𝒳} ‖f(x;θ_t) − f(x;θ_{t_i})‖`;
(c) *exact (mathematical) retention on 𝒳*: `Δ_i(t;𝒳) = 0` in exact arithmetic;
(d) *bitwise retention*: the deployed float outputs are identical bit for bit. (d) ⇒ (c) on the evaluated inputs,
not conversely: (c) only gives agreement up to floating-point non-associativity (§2.2, ⟦c04:T2.3-d⟧).
(e) *forgetting relative to the joint/Bayes reference* (needed when knowledge must be revised, §5.4):
`F^J_i(t) = L_i(θ_t) − L_i(θ^J_t)` where `θ^J_t` is the joint (all-data) optimum under the declared model of the world.

Directive §15 asks for per-task and worst-case reporting; every definition above is per task and per input set, and
the theory below bounds suprema, not averages.

---------------------------------------------------------------------------------------------------------------------

## 1. Decomposition of forgetting

### 1.1 Parameter-space decomposition

**Proposition 1.1 (exact decomposition) [THM-ours, classical].** Let `L` be `C²` on the segment `[θ, θ+Δ]`. Then
```
L(θ+Δ) − L(θ) = ∇L(θ)ᵀΔ  +  ∫₀¹ (1−s) Δᵀ ∇²L(θ+sΔ) Δ ds
             = ∇L(θ)ᵀΔ  +  ½ Δᵀ∇²L(θ)Δ  +  R₃,     |R₃| ≤ (M₃/6)‖Δ‖³ if L is C³ with ‖∇³L‖ ≤ M₃ on the segment.
```
*Proof.* Taylor's theorem with integral remainder applied to `φ(s) = L(θ+sΔ)`: `φ(1) = φ(0) + φ'(0) + ∫₀¹(1−s)φ''(s)ds`,
`φ'(0) = ∇L(θ)ᵀΔ`, `φ''(s) = Δᵀ∇²L(θ+sΔ)Δ`; the cubic bound is the Lagrange remainder of the third-order expansion. ∎

Check: `R₃/‖Δ‖³` stays bounded (≈1.25–1.36 along the new-task SGD direction, ≈0.01–0.04 along random directions) as
`‖Δ‖ → 0` on a 321-parameter tanh MLP ⟦c01:P1.2⟧.

**Corollary 1.2 (one SGD step on a new task) [THM-ours].** With `Δ = −η g_new`,
`F_old = −η⟨g_old, g_new⟩ + (η²/2) g_newᵀ H_old g_new + O(η³)`.
(i) *Gradient interference* is the first term: negative inner product ⇒ forgetting at first order.
(ii) If the old task is at a stationary point (`g_old = 0`, the normal situation once a task has been learned), the
first term vanishes and forgetting is **governed by curvature**; at a local minimum `H_old ⪰ 0`, so *every* small step
not in `null(H_old)` forgets, to second order, irrespective of gradient alignment. In ⟦c01:P1.2b⟧ the first-order term
is `3·10⁻¹¹` while the measured forgetting is `1.56·10⁻⁴`, equal to the curvature term to 3 digits.
Consequence for gradient-alignment constraints of the GEM/A-GEM type (`⟨g_mem(θ_t), Δ⟩ ≤ 0` with memory gradients at
the current parameters; mechanism stated from the constraint form, papers not re-sourced here): at an old optimum the
constraint is vacuous (`g_old = 0`), so it becomes active only after the old loss has already risen by curvature; once
active it bounds the per-step *first-order* increase, leaving `O(‖δ_t‖²)` per step — the same `O(η)`-at-fixed-path-length
behaviour as Thm 2.5, not exact retention. (Statement about the mechanism, not an empirical claim about GEM.)

**Proposition 1.3 (Gauss–Newton split; curvature = functional change) [THM-ours, classical].** For squared loss
`L(θ) = (1/n)Σ‖f(x_j;θ) − y_j‖²`, `∇²L = (2/n)Σ J_jᵀJ_j + (2/n)Σ_j Σ_c r_{jc} ∇²f_c(x_j;θ)` with residuals `r = f − y`.
At a zero-residual optimum the second term vanishes and `½Δᵀ∇²LΔ = (1/n)Σ‖J_jΔ‖² = (1/n)Σ‖f(x_j;θ+Δ) − f(x_j;θ)‖² + O(‖Δ‖³)`.
*Proof.* Differentiate `L` twice; at `r = 0` use `f(θ+Δ) − f(θ) = JΔ + O(‖Δ‖²)`. ∎
Hence, at an interpolating old optimum, *second-order loss forgetting is exactly first-order functional drift on the old
inputs*; quadratic penalties (EWC-type Fisher penalties [PR: Kirkpatrick et al.], §11) approximate this term and inherit
its locality. Check: Hessian equals `(2/n)JᵀJ` to rel. `1.8·10⁻⁹`; `½ΔᵀHΔ = 1.6788·10⁻⁸` vs functional change
`1.6791·10⁻⁸` ⟦c01:P1.3, P1.3b⟧.

Over a trajectory `θ_0 → θ_T`, Proposition 1.1 applied to the total displacement `D = θ_T − θ_0` gives
`F_old(T) = g_oldᵀD + ½DᵀH_oldD + O(‖D‖³)`: what matters is the *net displacement* relative to the old optimum, not the
number of steps. Small steps do not imply small forgetting.

### 1.2 Compositional models: head interference, representation drift, routing

Let `f(x) = Σ_{m=1}^{K} π_m(x) h_m(g(x))` with shared trunk `g` (parameters `ω`), heads `h_m` (parameters `ψ_m`) and a
router `π(x) = π(x; ρ, g(x))` (soft: simplex weights; hard: one-hot). Primes denote values after an update.

**Proposition 1.4 (exact three-way split) [THM-ours].** For every input `x`, with `z = g(x)`, `z' = g'(x)`:
```
f'(x) − f(x) =  Σ_m (π'_m − π_m) h'_m(z')            [routing / selection change]
              + Σ_m π_m [h'_m(z) − h_m(z)]            [head interference at fixed representation]
              + Σ_m π_m [h'_m(z') − h'_m(z)]          [representation drift of the shared trunk, seen through new heads]
```
*Proof.* Expand; the six sums telescope to `Σπ'_m h'_m(z') − Σπ_m h_m(z)`. ∎ ⟦c02:P1.4⟧ (error `1.1·10⁻¹⁵`; on a random
update all three terms are of the same order: 17.2 / 9.9 / 14.4 for a total of 24.7).
Bounds: `‖drift term‖ ≤ max_m Lip(h'_m)·‖z' − z‖` and `‖head term‖ ≤ max_m sup‖h'_m − h_m‖`, so freezing heads leaves
only drift + routing; freezing the trunk leaves head + routing; *freezing both still leaves routing* (Prop. 1.5).

**Proposition 1.5 (routing degradation) [THM-ours].**
(a) *Soft-gate expansion changes old outputs with all old parameters frozen.* If `π = softmax(Gz)` and an expert with
logit `a_{K+1}(z)` and head `h_{K+1}` is appended, then exactly
`f_new(x) = Z/(Z+e^{a_{K+1}}) · f_old(x) + e^{a_{K+1}}/(Z+e^{a_{K+1}}) · h_{K+1}(z)`, `Z = Σ_{m≤K} e^{a_m}`.
The old function is preserved on `x` iff `e^{a_{K+1}(z)}(h_{K+1}(z) − f_old(x)) = 0`, i.e. (for a finite logit)
never generically. ⟦c02:P1.5a, P1.5a'⟧ (change 4.6; formula error `1.3·10⁻¹⁵`).
(b) *Hard top-1 gate with a certified margin preserves bitwise.* If on the protected input set `𝒳` the new logit
satisfies `a_{K+1}(g(x)) < max_{m≤K} a_m(g(x))` for all `x ∈ 𝒳` (and ties are broken deterministically), selection is
unchanged on `𝒳`, hence outputs are identical. For a continuous domain the margin must be *certified* (e.g. interval
bounds on `𝒳`), not sampled. ⟦c02:P1.5b⟧ (bitwise identical); without margin the new expert captured 100% of old inputs
in that instance ⟦c02:P1.5c⟧.
(c) *Discontinuity.* For hard routing the map `θ ↦ f(x;θ)` is discontinuous at ties: a parameter change of norm
`3·10⁻³` changed an output by 2.16 ⟦c02:P1.5d⟧. First-order (Jacobian/Fisher) analyses are blind to this term.

### 1.3 Optimizer-state and regulariser contributions

**Proposition 1.6 (parameters move with zero data gradient) [THM-ours].** Write a generic first-order optimizer step
as `Δθ_t = −η_t [ D_t m_t + λ_dec θ_{t−1} ]` with `m_t = Σ_{s≤t} c_{t,s} g_s` (momentum), `D_t` a preconditioner built from
past gradients (Adam: `diag(1/(√v̂_t+ε))`), `λ_dec` decoupled weight decay. Then
(a) with `g_s = 0` for all `s > t_0`, heavy-ball momentum (`m_t = μ m_{t−1} + g_t`, `Δθ_t = −η m_t`) moves the
parameters by exactly `Σ_{t>t_0} Δθ_t = −η μ/(1−μ) · m_{t_0}`;
(b) decoupled decay alone gives `θ_t = (1−ηλ)^{t−t_0}θ_{t_0}`, so a linear model's outputs on every old input are
multiplied by `(1−ηλ)^{t−t_0}` — forgetting with no data at all.
*Proof.* (a) `m_{t_0+j} = μ^j m_{t_0}`; sum the geometric series. (b) immediate. ∎ ⟦c02:P1.6a, P1.6b⟧ (errors ≤ `6·10⁻¹⁵`).
Consequence: in any retention argument the optimizer state is part of the learner state; task boundaries with stale
moments are a forgetting mechanism by themselves (§6).

**Proposition 1.7 (loss of plasticity: dead ReLU units are absorbing) [THM-ours].** If a hidden ReLU unit has
pre-activation `≤ 0` on every training input, its incoming weights and bias receive exactly zero gradient, so under
(stochastic) gradient descent without weight decay/noise on the same input distribution it stays dead forever.
*Proof.* `∂L/∂w_unit = Σ_j δ_j 1[w·x_j+b>0] x_j = 0`. ∎ ⟦c02:P1.7⟧. (Plasticity loss through dead units is a
*capacity* loss of the trainable subspace; it interacts with §3: a protected-subspace method plus dead units can leave
fewer free directions than the rank count suggests.)

### 1.4 Forgetting without any parameter change: distributions, visitation, bootstrapping

**Proposition 1.8 (endogenous data) [THM-ours].** Performance is a functional of the parameters *and* of the
distribution on which the function is evaluated. If that distribution is produced by the agent itself, retention of a
module's parameters (even bitwise) does not imply retention of the task.
(a) Supervised: `L_i(θ; D') − L_i(θ; D_i) ≠ 0` in general for an unchanged `θ` if the evaluation/input pipeline shifts
`D_i → D'` (e.g. a changed preprocessing feeding a frozen module, ⟦c04:T2.3-a⟧).
(b) RL: for discounted return `V^π(μ₀) = (1−γ)^{-1} E_{(s,a)∼d^π_{μ₀}}[r(s,a)]`, where the occupancy `d^π` depends on the
*whole* policy. If a hierarchical agent keeps a sub-policy `π_low` frozen but changes the component that decides which
states `π_low` is invoked in (or the initial-state distribution it hands over), `d^π` changes and so does the return of
the task `π_low` was trained for.
(c) Value staleness: a frozen value network `V_θ` was consistent with `π_old` (`V_θ ≈ V^{π_old}`); after the policy changes,
`V^{π_new} ≠ V^{π_old}` and the same `θ` is now wrong — "forgetting" of an accurate evaluation with zero parameter change.
(d) Bootstrapped targets propagate changes in *other* states' values to states whose parameters were not touched
(quantified in Prop. 8.4).
*Proof.* (a), (c) are definitional; (b) the occupancy identity is the standard rewriting of the discounted return
(sum over `t` of `γ^t E r(s_t,a_t)` normalised by `(1−γ)`); it depends on the policy at every state. ∎
Checks: (a) ⟦c04:T2.3-a⟧; (d) ⟦c15:P8.4⟧; (b)/(c) ⟦c15:P1.8b, P1.8c⟧.

### 1.5 Map of mechanisms (DIRECTIVE §5 list → where treated)

| mechanism | formal handle | result |
|---|---|---|
| gradient interference | first-order term `−η⟨g_old,g_new⟩` | 1.2 |
| parameter sharing / higher-order curvature | `½DᵀH_oldD`, cubic remainder; Jacobian-null-space is first-order | 1.1, 1.3, 2.5–2.7 |
| representation drift / routing degradation | exact three-way split; soft-gate expansion; routing discontinuity | 1.4, 1.5 |
| loss of plasticity | dead units absorbing; saturation of free directions | 1.7, 3.2 |
| saturation of protected subspaces | `P − rank`; layer-wise saturation | 3.1–3.6 |
| optimizer-state dynamics | stale momentum, preconditioner non-commutation, weight decay | 1.6, 6.1–6.5 |
| distribution / visitation shift | endogenous data, TD fixed point dependence on `D` | 1.8, 8.3, 8.5 |
| bootstrapping error | propagation bound `γp/(1−γ+γp)` | 8.4 |
| insufficient capacity | linear readout, width-1 net, measure-zero interpolation | 5.2–5.4 |
| information limits of finite state | Fano bound | 5.1 |

---------------------------------------------------------------------------------------------------------------------

## 2. Exact functional preservation

### 2.1 Linear-in-parameters models

**Theorem 2.1 (exact preservation in linear-in-parameter models) [THM-ours, elementary].** Let `f(x;W) = Wᵀφ(x)` and
let `Φ_old` stack the old feature vectors. For an update `ΔW`:
(a) `f(x; W+ΔW) = f(x; W)` for all old inputs **iff** `Φ_old ΔW = 0`, i.e. every column of `ΔW` lies in `null(Φ_old)`;
(b) then the same holds for **every** input `x` with `φ(x) ∈ rowspace(Φ_old)` (not only the stored ones);
(c) `null(Φ_old) = null(C)` with `C = Φ_oldᵀΦ_old = Σ φφᵀ`, so the constraint is computable from the `d×d` covariance
alone (no data retention), and it composes over tasks: `null([Φ_1;…;Φ_T]) = null(Σ_t C_t)`;
(d) for `x` with `φ(x) ∉ rowspace(Φ_old)` the output generally changes.
*Proof.* (a) `f(x_j;W+ΔW) − f(x_j;W) = ΔWᵀφ(x_j)`; all vanish iff `Φ_oldΔW = 0`. (b) `φ(x) = Φ_oldᵀc` ⇒
`ΔWᵀφ(x) = (Φ_oldΔW)ᵀc = 0`. (c) `Cv = 0 ⇒ vᵀCv = ‖Φ_old v‖² = 0`; conversely trivial; sums of PSD matrices have
null space equal to the intersection of null spaces. (d) `rowspace(Φ_old)^⊥ = null(Φ_old)`, so `φ(x) ∉ rowspace`
means `φ(x)` has a non-zero component `v ∈ null(Φ_old)`; `ΔW = v eᵀ` is admissible and changes the output at `x` by
`(vᵀφ(x))e ≠ 0`. ∎
Checks ⟦c03:T2.1a–e⟧: old outputs change by `1.6·10⁻¹³` (fp) under a large projected update; span inputs `10⁻¹⁴`;
generic inputs 66; covariance-projector = data-projector to `1.8·10⁻¹⁵`.
*Numerical note [EMP-ours].* Computing the null-space projector as `I − P_range` is unstable when `P_range ≈ I`
(saturation): in development of ⟦c03⟧ this produced a spurious "null-space" update that moved old outputs by 18.8.
Use an explicit orthonormal basis of the eigenvectors with eigenvalue `≤ τ·λ_max` and an explicit rank threshold `τ`;
the threshold is part of the guarantee (eigen-directions with eigenvalue below `τλ_max` are *not* protected exactly).

This is the setting of the Ideal Continual Learner's continual linear regression, which stores a common minimiser and
an orthonormal basis of `∩ null(X_t)` [THM-src: Peng, Giampouras, Vidal 2023, §3.1.2, Prop. 5]. Theorem 2.1(c) shows the
basis can equivalently be maintained from the accumulated covariance.

### 2.2 Structurally isolated modules: the retention invariant

**Definition 2.2 (pathway and dependency closure).** Model the deployed system as a directed acyclic computation graph
whose nodes are operations with (possibly empty) parameter/state tensors (weights, normalisation running statistics,
tokenizer/encoder versions, lookup tables, routing tables, random seeds of stochastic layers) and whose sources are the
raw observations. For an output node `o` and an input set `𝒳`, the *dependency closure* `Anc(o)` is the set of all
ancestors of `o` plus the routing/selection nodes that decide whether and with what weight `o` contributes to the final
output, plus the aggregation nodes between `o` and the final output.

**Theorem 2.3 (retention invariant) [THM-ours].** Let `t_0 < t`. Suppose that for every node `v ∈ Anc(o)`:
(R1) *parameters and state frozen*: the parameter/state tensors of `v` at `t` equal those at `t_0` (this includes
normalisation statistics, which must be in eval mode, and encoder/tokenizer versions);
(R2) *no new inputs into the closure*: no edge from a node outside `Anc(o)` enters a node of `Anc(o)` other than edges
whose contribution is provably zero on `𝒳` (e.g. a gate certified closed on `𝒳`, Prop. 1.5(b));
(R3) *selection invariance*: every routing/selection decision in `Anc(o)` is a deterministic function of nodes in
`Anc(o)` (so it is frozen by R1–R2), or is certified to select identically on `𝒳`;
(R4) *aggregation invariance*: the combination of `o` with other branches at the output is frozen and the other
branches' contributions on `𝒳` are frozen or certified zero (Prop. 1.5(a) shows a softmax mixture violates this when
experts are added);
(R5) *determinism*: stochastic nodes use fixed seeds or are disabled at evaluation.
Then `f_t(x) = f_{t_0}(x)` for all `x ∈ 𝒳` in exact arithmetic. If in addition
(R6) *numerical environment frozen*: same kernels, dtype, device, reduction order and **batch composition/shape**,
then the outputs are bitwise identical.
*Proof.* Induction over a topological order of `Anc(o)`. Sources are the raw inputs (identical). A node's output is a
function of its frozen parameters/state (R1) and of its inputs, which by R2 come from nodes of `Anc(o)` that are
identical by the induction hypothesis (or contribute zero on `𝒳`); selections are identical by R3; the final
aggregation by R4; stochasticity is removed by R5. Under R6 every floating-point operation is replayed on identical
operands in identical order, hence identical results. ∎
Check ⟦c04:T2.3⟧: frozen Linear–BN–ReLU–Linear pathway is bitwise identical after Adam training of other modules.
**Necessity of each condition (counterexamples, all [EMP-ours] in ⟦c04⟧, float32):**
R1 violated by BatchNorm forwarded in train mode during new-task data flow (running-stat drift, *no gradient step*):
change 0.20 ⟦T2.3-b⟧. R2 violated by a shared input normaliser with running statistics: 0.54 ⟦T2.3-a⟧, or by a shared
trainable encoder below a frozen head: 2.07 ⟦T2.3-e⟧. R3 violated by a learned router re-trained without task-1 routing
data: selection rate of the protected expert on task-1 inputs dropped 0.91 → 0.74 ⟦T2.3-c⟧. R4: Prop. 1.5(a).
R6: the same frozen float32 pathway evaluated per-sample vs in a batch of 64 is **not** bitwise equal (max difference
`2.4·10⁻⁷` with 1 thread, `1.8·10⁻⁷` in a 4-thread run — the thread count itself changes bits) even with
`torch.use_deterministic_algorithms(True)` ⟦T2.3-d⟧ — so "bitwise retention" claims must pin
batch shape and kernels; otherwise the honest claim is "exact up to floating-point reassociation".

### 2.3 Nonlinear networks: Jacobian null-space constraints are first-order only

Let `F(θ) = f(X_old; θ) ∈ ℝ^m` (`m = n_old k`), `J = ∂F/∂θ`.

**Proposition 2.4 (second-order leakage; stale projection) [THM-ours].** Suppose all updates lie in a fixed subspace
`𝒩 ⊆ null(J(θ*))` (OGD-style: the subspace is computed once at the old optimum `θ*` and stored; GPM's layer-wise
subspace is a special case on which `F` is exactly constant, Thm 3.4, so its leakage is zero), so the net
displacement `D = θ − θ*` satisfies `J(θ*)D = 0` exactly. If each `F_c` is `C²` on the segment with
`β_c = sup_{s∈[0,1]} ‖∇²F_c(θ*+sD)‖₂`, then
```
|F_c(θ) − F_c(θ*)| ≤ ½ β_c ‖D‖²       for every old output coordinate c,
```
and the bound is attained in Example 2.6. The leakage depends on the **net displacement**, not the step size or count.
*Proof.* Prop. 1.1 applied to `F_c` with `∇F_c(θ*)ᵀD = 0`: `F_c(θ) − F_c(θ*) = ∫₀¹(1−s)Dᵀ∇²F_c(θ*+sD)D ds`, whose
modulus is `≤ β_c‖D‖²∫₀¹(1−s)ds`. ∎
Checks: tanh MLP (193 params, 6 old points, complete Jacobian basis, conflicting new task): `J(θ*)D = 6·10⁻¹⁵`
(first-order invariant exact) yet old outputs drift with log–log slope 2.29 vs `‖D‖` for `‖D‖ < 0.3`, bound respected
(max ratio 0.09), and at convergence the old outputs moved by up to 1.97 — the old task is essentially erased while the
new loss is `3.5·10⁻⁸` ⟦c05:P2.4-mlp, P2.4-bound, P2.4-first⟧. Larger net (1666 params), OGD with complete basis:
drift 1.11 ⟦c07:P2.4-ogd⟧. This matches OGD's own locality caveat (the projection is justified "in a close vicinity of the
optimum"; large learning rates degrade it) [THM-src/EMP-src: Farajtabar et al. 2019, §3–4].

**Theorem 2.5 (re-linearised projection: preservation up to O(η)) [THM-ours].** Suppose the stored old *inputs* are
available, and each step is `δ_t = −η Π_t g_t` with `Π_t` the orthogonal projector onto `null(J(θ_t))` (the Jacobian
re-evaluated at the current parameters). If `‖∇²F_c‖ ≤ β` on a set containing the path and `‖Π_t g_t‖ ≤ G`, then
```
|F_c(θ_T) − F_c(θ_0)| ≤ ½ β Σ_t ‖δ_t‖² ≤ ½ β η G · 𝓛,      𝓛 = Σ_t ‖δ_t‖ (path length).
```
For fixed path length the error is `O(η)` and vanishes in the gradient-flow limit; if `rank J` is constant near the
path, the flow stays on the level-set manifold `{θ : F(θ) = F(θ_0)}` exactly.
*Proof.* Per step, Prop. 1.1 with `J(θ_t)δ_t = 0` gives `|F_c(θ_{t+1}) − F_c(θ_t)| ≤ ½β‖δ_t‖²`; sum and use
`‖δ_t‖² ≤ ηG‖δ_t‖`. In continuous time `dF/dt = J(θ)θ̇ = −J Π g = 0`. ∎
Price: the old inputs (or a generator of them) must be stored and `J` recomputed — this is a replay-type memory cost,
not available to methods that keep only a stale basis.

**Example 2.6 (explicit counterexample with total forgetting under exact first-order constraints) [THM-ours].**
Two parameters `θ = (u, v)`, model `f(0;θ) = uv` (old input), `f(1;θ) = u` (new input), i.e. `f(x;u,v) = u(v(1−x)+x)`.
Old task `f(0) = 1`, solved at `θ* = (1,1)`; new task `f(1) = 2`, loss `½(u−2)²`.
* `J(θ*) = (v,u) = (1,1)`, `null(J(θ*)) = span(1,−1)`. Projected gradient of the new loss onto this fixed null space
  is `((u−2)/2)(1,−1)`, so the iterates are `(1+s, 1−s)`; the new task is solved at `s = 1`, where the old output is
  `uv = 1 − s² = 0`. **Every step satisfied the first-order constraint exactly; the old output went from 1 to 0.**
  Here `‖∇²(uv)‖ = 1`, `‖D‖² = 2s²` and `|uv − 1| = s² = ½·1·‖D‖²`: Prop. 2.4 is tight.
* The zero-forgetting solution exists: `(u,v) = (2, ½)` fits both (shared-multitask assumption holds). Re-linearised
  projection (Thm 2.5) follows `uv = const`; discretised, the final error halves when `η` halves (ratios 2.04, 2.02,
  2.01) and converges to `(2.000, 0.499)` ⟦c05:C2.4a, C2.4b, T2.5, T2.5b⟧.

**Theorem 2.7 (exact preservation on a finite stored set is a manifold constraint) [THM-ours].** If `F` is `C^1` and
`rank J(θ) = r` for all `θ` in a neighbourhood of `θ*`, then `𝓜 = {θ : F(θ) = F(θ*)}` is, near `θ*`, an embedded
`C¹` submanifold of dimension `P − r` with tangent space `null(J(θ*))`. Hence exact preservation of outputs on finitely
many stored inputs together with non-trivial parameter change is possible whenever `r < P` — but the feasible set is
curved, so straight moves along `null(J)` leave it at second order (Prop. 2.4) unless followed by a retraction onto
`𝓜` (e.g. Gauss–Newton correction `θ ← θ − J⁺(F(θ) − F(θ*))` using the stored inputs).
*Proof.* Constant-rank theorem. ∎ (Classical, not re-sourced.) This is the nonlinear analogue of the ICL feasible set
`K_t` [THM-src: Peng et al. 2023, Def. 1, Prop. 1], restricted to a finite input set and a local chart.

### 2.4 When is exact preservation on an *input region* possible in a nonlinear net?

**Theorem 2.8 (analytic networks cannot preserve a region and change anything) [THM-ours; elementary consequence of the
identity theorem].** Let `Ω ⊆ ℝⁿ` be open and connected and suppose `x ↦ f(x;θ)` is real-analytic on `Ω` for every `θ`
(true for compositions of affine maps with tanh, sigmoid, softplus, GELU `xΦ(x)`, exp/softmax, `LayerNorm` with `ε>0`,
and products thereof). If `f(·;θ') = f(·;θ)` on a non-empty open `U ⊆ Ω`, then `f(·;θ') = f(·;θ)` on all of `Ω`.
Hence **exact** preservation on any open old-input region forbids any functional change anywhere in `Ω`: such a network
cannot learn anything new (as a function on `Ω`) without changing old outputs somewhere in every open old region.
*Proof.* `h = f(·;θ') − f(·;θ)` is real-analytic on connected `Ω` and vanishes on an open set, hence all its derivatives
vanish at a point of `U`, hence (power-series expansion + connectedness) `h ≡ 0` on `Ω`. ∎
**Caveats (important).** (i) The theorem is exact, not quantitative: in ⟦c06⟧ a first-order perturbation that changes a
tanh network by `10⁻⁷` on `[−1,1]` changes it by 8.8 at `x = 3` (unit-norm direction) [EMP-ours] — approximate
preservation on a region with large change elsewhere is entirely possible for analytic nets; analytic continuation is
ill-conditioned. (ii) It does not apply to finite input sets (Thm 2.7) — e.g. a finite vocabulary of token sequences.
(iii) It is about *functions*, so parameter symmetries (permutations) are compatible and useless for learning.

**Proposition 2.9 (piecewise-linear and gated networks: exact regional preservation is possible) [THM-ours].**
Let `f` be a ReLU network and `𝒳` an input region. (a) Appending a hidden unit (any layer) whose pre-activation is
`≤ 0` on `𝒳` — certified, e.g., for a first-layer unit on a polytope `𝒳 = conv{v_1..v_q}` by the `q` vertex inequalities
`w·v_j + b ≤ 0`, and for deeper units by interval/linear bound propagation over `𝒳` — leaves `f` unchanged on `𝒳` for
*any* outgoing weights, while changing `f` wherever the unit is active. (b) More generally, any modification confined to
units that are certified inactive on `𝒳`, with the upstream activations on `𝒳` unchanged, preserves `f` on `𝒳`.
*Proof.* On `𝒳` the new/modified units output `relu(≤0) = 0`, so the downstream sums are unchanged. ∎
Check: a new unit `c·relu(x − 1.5)` fits a new target at `x = 3` exactly with **bitwise identical** outputs on `10⁵`
points of `[−1,1]` ⟦c06:P2.7b⟧; first-order trade-off for ReLU keeps an O(1) change at `x=3` at `10⁻¹²` change on
`[−1,1]`, while for tanh the achievable change decreases monotonically as the protected-region change → 0 ⟦c06:T2.6-num, P2.7⟧.

**Summary 2.10 (characterisation of exact preservation) [THM-ours, assembling 2.1–2.9 and 3.4].**
Exact (non-trivial) preservation is possible
1. in linear-in-parameter models, on all inputs whose features lie in the span of protected features (Thm 2.1);
2. in any architecture, for a pathway satisfying the retention invariant R1–R5 (bitwise with R6) (Thm 2.3);
3. in feed-forward nets, on a **finite stored input set**, via layer-wise input-space constraints (Thm 3.4, exact, linear
   feasible set) or via the curved level-set manifold with retraction (Thm 2.7);
4. on **input regions**, only through non-analytic structure: certified-inactive piecewise-linear units, hard gates with
   certified margins, or isolation (Prop. 2.9, 1.5(b)); never in analytic nets (Thm 2.8).
Jacobian/gradient null-space constraints (OGD-type) give only first-order preservation (Prop. 2.4) and can fail totally
(Example 2.6, ⟦c05⟧, ⟦c07⟧).

---------------------------------------------------------------------------------------------------------------------

## 3. Capacity: free directions, saturation, reachability, expansion

**Definition 3.1 (protected subspace, free dimension).** After tasks `1..T`:
linear model — protected column space `𝒫_T = rowspace([Φ_1;…;Φ_T]) ⊆ ℝ^d`, free dimension per output `d − r_T`,
`r_T = rank(Σ_t C_t)`; Jacobian (OGD-type) — `𝒫_T = rowspace([J_1;…;J_T])`, free dimension `P − rank`;
layer-wise (GPM-type, Thm 3.4) — per layer `ℓ` with input dimension `d_ℓ` (incl. bias) and output dimension `o_ℓ`,
`𝒫_T^ℓ = span` of stored layer inputs, free dimension `Σ_ℓ o_ℓ (d_ℓ − r^ℓ_T)`.

**Proposition 3.2 (monotone saturation) [THM-ours].** `r_T` is non-decreasing in `T`; for features in general position
(e.g. drawn from any distribution with a density) `r_T = min(d, Σ_{t≤T} n_t)` almost surely. Once `r_T = d`, the only
update that preserves all old outputs exactly is `ΔW = 0`. (Same statements per layer for Def. 3.1 layer-wise.)
*Proof.* Monotonicity: null spaces of stacked matrices shrink. Genericity: the set of `n×d` matrices of rank
`< min(n,d)` is a proper algebraic subset, hence Lebesgue-null. Last claim: Thm 2.1(a). ∎ ⟦c03:P3.1⟧: ranks
6,12,…,36,40,40,… for `d = 40`, 6 samples/task.

**Theorem 3.3 (reachability ⇔ consistency; minimal expansion = rank of the unexplained residual) [THM-ours].**
Linear model with current `W`, old features `Φ_o`, new task `(Φ_n, Y_n)`, `N` an orthonormal basis of `null(Φ_o)`,
`C = Φ_n N`, `R = Y_n − Φ_n W`.
(a) There is `ΔW` with `Φ_oΔW = 0` and `Φ_n(W+ΔW) = Y_n` **iff** the stacked system
`[Φ_o; Φ_n] W' = [Φ_oW; Y_n]` is consistent, iff `(I − Π_C)R = 0` (`Π_C` = projector onto `col(C)`).
(b) If inconsistent, the smallest number of additional features that (i) vanish on all old inputs and (ii) may take
arbitrary values on the new inputs, such that the new task becomes exactly fittable with zero change of old outputs,
equals `rank((I − Π_C)R) ≤ min(n_new, k)`.
*Proof.* (a) `ΔW = NM` parametrises all old-preserving updates; we need `CM = R`, solvable iff `R ∈ col(C)` columnwise
iff `(I−Π_C)R = 0`; the stacked system is the same condition written for `W' = W + NM`. (b) With new features `Ψ_n`
(zero on old inputs, so new weights never affect old outputs) we need `CM + Ψ_nV = R`, i.e. `Ψ_nV = R − CM` for some
`M`; the number of features needed is `min_M rank(R − CM)`. Lower bound: `rank(R − CM) ≥ rank((I−Π_C)(R − CM)) =
rank((I−Π_C)R)`. Attained by `M = C⁺R` with `Ψ_n` a basis of `col((I−Π_C)R)`. ∎
⟦c03:T3.2, T3.3⟧: before saturation random targets reachable (residual `9·10⁻¹⁴`); after saturation random targets
unreachable (residual 17.9) but targets consistent with a shared `W*` reachable (`2·10⁻¹⁴`), as predicted; appending
features vanishing on old inputs restores exact reachability.
(a) is the linear instance of the ICL shared-multitask assumption: zero-forgetting learning of task `t` is possible
iff the tasks have a common minimiser [THM-src: Peng et al. 2023, Assumption 1, Prop. 1]. Note the difference: ICL
constrains to old *global minimisers*, (a) constrains to old *predictions*; they coincide for interpolating fits.
(b) is the precise sense in which "growth can track the rank of genuinely novel information" (DIRECTIVE Part 4 Q4):
the minimal exact expansion is the rank of what the protected model cannot express, not the number of samples.

**Theorem 3.4 (layer-wise input-space projection is exact on stored inputs) [THM-ours; formalises the argument of GPM].**
Let `f` be a feed-forward net `h_0 = x`, `h_ℓ = σ_ℓ(W_ℓ [h_{ℓ−1}; 1])` (`σ_L = id`), with old inputs `X_old` and
stored layer-input matrices `H_{ℓ−1} = [h_{ℓ−1}(x); 1]_{x∈X_old}` computed at `θ*`. If the **net** displacement of
every layer satisfies `ΔW_ℓ H_{ℓ−1} = 0` (i.e. `ΔW_ℓ = ΔW_ℓ(I − M_ℓM_ℓᵀ)` with `M_ℓ` a *complete* orthonormal basis of
`col(H_{ℓ−1})`), then `f(x; θ*+Δθ) = f(x; θ*)` for every `x ∈ X_old`, exactly, for any number of steps.
Moreover the feasible set `𝒮 = {Δθ : ΔW_ℓH_{ℓ−1} = 0 ∀ℓ}` is a linear subspace with `𝒮 ⊆ null(J(θ*))`, generally
strictly.
*Proof.* Induction on `ℓ`: `h_0(x) = x` unchanged; if `h_{ℓ−1}(x)` is unchanged then `[h_{ℓ−1}(x);1]` is a column of
`H_{ℓ−1}`, so `(W_ℓ+ΔW_ℓ)[h_{ℓ−1};1] = W_ℓ[h_{ℓ−1};1]` and `h_ℓ(x)` is unchanged. `𝒮` is a product of linear spaces.
Since `F` is constant on the affine set `θ* + 𝒮`, its derivative along `𝒮` vanishes: `𝒮 ⊆ null(J(θ*))`. ∎
**Conditions that the proof needs (each falsified in ⟦c07⟧ when dropped):** complete bases (energy-threshold truncation
`ε_th = 0.97` → drift 0.94, ⟦T3.4-trunc⟧); the constraint on the *final* displacement (Adam with only gradients
projected → drift 1.79; projecting the final displacement → `4.8·10⁻¹⁵` ⟦T6.1-gpm, T6.3-gpm⟧); frozen normalisation
statistics; guarantee only on the stored inputs: affine combinations of old inputs drift by 0.66 ⟦T3.4-span⟧ (layer 1 is
preserved on the span, deeper layers are not, because `h_1` of a span point is not in `col(H_1)`).
Checks: 3000 SGD steps at lr 0.05 on a conflicting task, drift `2.0·10⁻¹⁴`; OGD with complete Jacobian basis on the same
run, drift 1.11; GPM displacement satisfies `J D/‖D‖ = 6·10⁻¹⁵` ⟦c07:T3.4, P2.4-ogd, T3.4-sub⟧.
The GPM paper builds per-layer bases from layer-input activations by SVD with threshold `ε_th`, projects gradients as
`g − gMMᵀ`, trains with plain SGD, and argues that `ΔW x = 0` for old representations means no interference, treating
residual interference as controlled by `ε_th` [THM-src/EMP-src: Saha, Garg, Roy 2021, §4–5, §7]. Theorem 3.4 states the
exact conditions under which that argument is a theorem.

**Proposition 3.5 (price of exactness: capacity of the two feasible sets) [THM-ours + EMP-ours].**
`dim 𝒮 = Σ_ℓ o_ℓ(d_ℓ − r^ℓ)` versus `dim null(J) = P − rank J ≥ P − n_old k`. In ⟦c07⟧ (P = 1666, 10 old points):
1006 vs 1646 free dimensions ⟦T3.4-cap⟧. Layer-wise exactness costs capacity, and **layer 1 saturates after
`d_0 + 1` generic old inputs** (`d_0` = input dimension): for low-dimensional state inputs (typical of control/agentic
state vectors) the first layer becomes completely frozen almost immediately. Expansion (new units, new layers, wider
inputs via fixed feature maps) is then the only exact way to continue learning (Thm 3.3(b), Prop. 2.9).

**Proposition 3.6 (memory of the protection mechanism) [THM-ours, counting].** Linear/analytic: `d(d+1)/2` (covariance)
or `d·r` (basis). OGD with stored gradient directions: `P·r_J` floats — linear in the number of protected directions
and in `P`. Layer-wise: `Σ_ℓ d_ℓ r^ℓ ≤ Σ_ℓ d_ℓ²`. ICL linear regression: `d·dim(∩null)` plus a minimiser [THM-src: Peng et
al. 2023 §3.1.2 note that this storage does not grow because the null space shrinks]. Exact retention therefore always
has a memory price that is quadratic in a width (`d_ℓ²`) or linear in `P` per protected direction.

---------------------------------------------------------------------------------------------------------------------

## 4. Sufficient statistics: when incremental = joint, and what must be retained

### 4.1 Quadratic losses

**Theorem 4.1 (ridge sufficiency, order invariance, RLS) [THM-ours; classical, not re-sourced].** For
`J_t(W) = λ‖W‖_F² + Σ_{i≤t}‖y_i − Wᵀz_i‖²` with `λ > 0`:
(a) `J_t(W) = tr(WᵀA_tW) − 2tr(WᵀB_t) + c_t` with `A_t = λI + Σz_iz_iᵀ`, `B_t = Σz_iy_iᵀ`, `c_t = Σ‖y_i‖²`; so
`(A_t, B_t, c_t)` (`d(d+1)/2 + dk + 1` numbers) determines `J_t` exactly, the minimiser `W_t = A_t^{-1}B_t` and the
attained loss; the statistics are invariant to the order of presentation and updated by rank-one additions.
(b) (RLS) With `P_t = A_t^{-1}`, `P_t = P_{t−1} − P_{t−1}z zᵀP_{t−1}/(1 + zᵀP_{t−1}z)` and
`W_t = W_{t−1} + P_t z (y − W_{t−1}ᵀz)ᵀ`, `P_0 = I/λ`, `W_0 = 0`, reproduce `W_t = A_t^{-1}B_t` exactly.
*Proof.* (a) Expand the squares. (b) Sherman–Morrison gives the `P` recursion. Then
`A_tW_{t−1} = A_{t−1}W_{t−1} + zzᵀW_{t−1} = B_{t−1} + zzᵀW_{t−1}`, so
`A_t^{-1}B_t = A_t^{-1}(B_{t−1} + zyᵀ) = W_{t−1} − P_tzzᵀW_{t−1} + P_tzyᵀ = W_{t−1} + P_tz(y − W_{t−1}ᵀz)ᵀ`. ∎
⟦c08:T4.1, T4.1b⟧: stats+Cholesky, naive RLS, Cholesky rank-1 update and QR/square-root all agree with an exact
(256-bit) joint ridge solution to `≤ 4.5·10⁻¹⁵` relative at `κ ≈ 1.4`, and the result is order-invariant.
This is the mechanism behind analytic continual learners claiming equivalence to joint training (e.g. ACIL
[PR: Zhuang et al., NeurIPS 2022; claim read from abstract only]).

**Proposition 4.2 (exponential families) [THM-ours; classical].** If `p(x|η) = h(x)exp(ηᵀT(x) − A(η))`, the
log-likelihood of `x_1..x_n` is `ηᵀΣT(x_i) − nA(η) + const`; so `(n, ΣT(x_i))` is sufficient for MLE/MAP and for the
conjugate posterior, and incremental accumulation equals joint estimation exactly. ∎ (Gaussian likelihood with known
covariance and a linear mean is the case of Thm 4.1.)

**Proposition 4.3 (Bayesian linear-Gaussian = ridge = Kalman filter with static state) [THM-ours; classical].**
Prior `w ∼ N(0, τ²I)`, likelihood `y_i ∼ N(wᵀz_i, σ²)`: posterior `N(A^{-1}B, σ²A^{-1})` with `λ = σ²/τ²`. The Kalman filter
with transition `F = I`, process noise `Q = 0`, observation row `z_iᵀ`, noise `σ²`, `P_0 = τ²I` computes exactly this
posterior recursively. *Proof.* Completing the square; the KF update is Bayes' rule for jointly Gaussian variables and
coincides with Thm 4.1(b) after scaling `P = σ²A^{-1}`. ∎ ⟦c09:P4.3⟧ (mean `2.7·10⁻¹⁵`, cov `2.2·10⁻¹⁹`).
With `Q ≠ 0` the same filter tracks a drifting parameter (§5.4).

### 4.2 Non-quadratic losses: what must be retained

**Proposition 4.4 (retaining joint-optimality for arbitrary futures requires the loss function) [THM-ours].** Let
`L_past` be proper, convex, lower semicontinuous on `ℝ^P`. If a learner must output `argmin_θ L_past(θ) + q(θ)` for
every future quadratic `q(θ) = (1/2μ)‖θ − c‖²` (`μ > 0`, `c ∈ ℝ^P`) — the simplest possible "future data" — then its
state determines `L_past` up to an additive constant.
*Proof.* The outputs are the proximal map `prox_{μL_past}(c)`. For convex lsc `L`, `c − prox(c) ∈ μ∂L(prox(c))` and
every point of `dom ∂L` is attained as `prox(c)` for `c = x + μs`, `s ∈ ∂L(x)`; so the prox map determines the graph
of `∂L`, and two proper lsc convex functions with the same subdifferential differ by a constant (Rockafellar's
theorem; classical, not re-sourced). ∎ So "what must be retained" = the past loss *as a function*; whether that is
finite-dimensional is a property of the loss family:

**Proposition 4.5 (logistic regression has no fixed-size exact summary) [THM-ours].** For `L(θ) = Σ_i log(1+e^{−θᵀa_i})`
(`a_i = y_ix_i`, `y_i ∈ {±1}`):
(a) `L(θ) = Σ_i log(2cosh(θᵀa_i/2)) − ½θᵀΣ_ia_i` (identity, ⟦c09:P4.5a⟧, `5.7·10⁻¹⁴`);
(b) the function `L` determines the multiset of unsigned points `{±a_i : a_i ≠ 0}` and the sum `Σa_i`, and nothing
less: datasets that agree on both have identical loss functions (hence identical minimisers with any future data);
(c) consequently no *continuous* statistic of dimension `< n·d` (in particular none of fixed dimension) reproduces
joint logistic training for all datasets of size `n`; the minimal sufficient information grows like `n·d` numbers.
*Proof.* (a) `log(1+e^{−u}) = −u/2 + log(e^{u/2}+e^{−u/2})`. (b) "nothing less": the even part depends on the unsigned
multiset, the odd part on the sum. Identifiability: fix a generic direction `v` (so `c_i = vᵀa_i ≠ 0` for `a_i ≠ 0`) and let
`g_v(t) = Σ_i log cosh(tc_i/2)`. Its second derivative `Σ_i (c_i²/4) sech²(tc_i/2)` extends meromorphically to `ℂ`; the
`i`-th term has double poles exactly at `t = iπ(2m+1)/|c_i|`, `m ∈ ℤ`, and near each of them behaves like `−(t−t₀)^{-2}`
(since `cosh(tc/2) ≈ i(c/2)(t−t₀)` at `t₀ = iπ/c`). The pole of `g_v''` closest to the origin lies at `iπ/max_i|c_i|` and
only terms with `|c_i| = max` contribute there, so its coefficient `−#{i : |c_i| = max}` identifies the largest magnitude
and its multiplicity; subtract these (now known) terms and repeat. Hence `L` determines the multiset `{|vᵀa_i|}` for
generic `v`, i.e. the law of `|vᵀA|` (`A` uniform on the data), which is the law of `vᵀA_s` for the symmetrised (random
sign) empirical measure `A_s`; by Cramér–Wold these projections determine the law of `A_s`, i.e. the unsigned multiset
(directions `v` with some `c_i = 0` are a null set and are not needed). The linear part gives `Σa_i`. (c) Near a generic
dataset, unsigned multisets of `n` points form a space locally homeomorphic to `ℝ^{nd}`, and (b) says any statistic
reproducing `L` must be injective there (up to the sum); by invariance of domain no continuous statistic of dimension
`< nd` is injective on an open set of `ℝ^{nd}`. For finite-precision (`b`-bit) statistics the counting argument of
Thm 5.1 applies to any finite family of datasets with pairwise distinct loss functions. ∎
Checks ⟦c09:P4.5b, C4.6⟧: `{a, b, −a−b}` vs its negation — different data, identical loss (`7·10⁻¹⁵`), identical
minimisers with arbitrary future data; and two datasets with **identical first and second moments** (`ΣA`, `AᵀA` equal to
`10⁻¹⁴`) whose logistic minimisers differ by 2.6 — the `(A,B)` statistics that are exact for ridge ⟦T4.1c⟧ are not
sufficient for logistic loss.
**Relation to the literature.** Knoblauch, Husain & Diethe (2020) prove, in a set-theoretic framework (task "satisfying
sets"; optimal CL keeps parameters in the intersection `Sat_{1:t}`), that optimal CL is NP-hard when the satisfying sets
include polytopes or tropical hypersurfaces (Thm 1) and that, under storage/information-efficiency and finite
identifiability assumptions, optimal CL algorithms have "perfect memory" (Thm 2, Cor. 2) [THM-src]. Prop. 4.5 is a concrete,
quantitative instance for a standard convex loss: exactness forces memory proportional to the data.

### 4.3 Numerical analysis of exact analytic learners

**Lemma 4.6 (summation error) [THM-ours; classical].** Recursive floating-point summation of `x_1..x_N` gives
`|fl(Σx_i) − Σx_i| ≤ γ_{N−1}Σ|x_i|`, `γ_m = mu/(1−mu)`. *Proof.* Each partial sum incurs a relative error `≤ u`;
the `i`-th summand participates in `≤ N−1` roundings; expand `Π(1+δ_j)` and bound by `γ`. ∎ Compensated (Kahan)
summation has an error bound independent of `N` to first order (classical; not re-sourced) — we only rely on the measured
behaviour below.

**Proposition 4.7 (forward error of the analytic solution) [THM-ours; classical perturbation theory].** If the stored
statistics are `Â = A + E`, `B̂ = B + F` and the solver is backward stable (computes the exact solution of
`(Â + E_s)W = B̂ + F_s` with `‖E_s‖ ≤ c_d u‖Â‖`), then with `ε_A = (‖E‖+‖E_s‖)/‖A‖`, `ε_B = (‖F‖+‖F_s‖)/‖B‖` and
`κ ε_A < 1`:
```
‖Ŵ − W‖/‖W‖ ≤ κ(A)(ε_A + ε_B‖B‖/(‖A‖‖W‖)) / (1 − κ(A)ε_A)  ≤  κ(A)(ε_A + ε_B)/(1 − κ(A)ε_A).
```
*Proof.* `(A+Ẽ)(W + δ) = B + F̃` ⇒ `δ = (A+Ẽ)^{-1}(F̃ − ẼW)`; `‖(A+Ẽ)^{-1}‖ ≤ ‖A^{-1}‖/(1 − ‖A^{-1}‖‖Ẽ‖)`; and
`‖B‖ ≤ ‖A‖‖W‖`. ∎ With Lemma 4.6, accumulating `N` rank-one terms gives `ε_A ≲ N u` (worst case) and the forward error
`≲ κ(A)(N + c_d)u`. Measured [EMP-ours, ⟦c08⟧]:
* float64, `κ` from `10²` to `1.2·10¹⁰`: stats+Cholesky, Cholesky rank-1 update and QR/square-root stay within
  `100·d·κ·u` (e.g. `1.8·10⁻¹²`, `1.9·10⁻¹²`, `4.5·10⁻¹³` at `κ = 1.2·10¹⁰`) ⟦P4.7⟧.
* naive inverse (`P`-form) RLS is governed by the initialisation `P_0 = I/λ`, not by `κ(A_N)`: with `λ = 10⁻¹²` it has
  error `1.7·10⁻⁶` already at `κ = 10²` in float64, and in float32 errors from `2·10⁻²` (`κ = 10²`) to 23 (`κ = 10¹⁰`),
  up to `1.7·10⁵`× worse than QR ⟦c08:P4.8⟧ (script-local id; not Prop. 4.8).
* float32 accumulation of `A` over `N = 10⁶` updates: naive relative error grows `7·10⁻⁷ → 4.5·10⁻⁴`; Kahan-compensated
  stays at `2·10⁻⁸` ⟦P4.9⟧ (and both are within the `N·u` bound).
**Recommendation.** Accumulate `(A,B)` in float64 (or compensated float32), refactor (Cholesky) on demand, monitor
`κ(A)`; use square-root/QR forms when a forgetting factor or many solves per step are needed; never use the `P`-form in
float32. Downdating (removing data) is the delicate case, see Prop. 4.8.
**Proposition 4.8 (unlearning by subtraction is ill-conditioned) [THM-ours + EMP-ours].** Removing samples from the
statistics, `A_after = A_before − Σ_{removed}zzᵀ` (or hyperbolic downdating of the Cholesky factor), incurs absolute
errors of order `u‖A_before‖`, hence relative error `ε_A ≈ u‖A_before‖/‖A_after‖` and, by Prop. 4.7, forward error
`≲ κ(A_after)·(‖A_before‖/‖A_after‖)·u`, whereas refactoring from the retained data costs only `κ(A_after)·u`.
*Proof.* Rounding of the subtraction and of `A_before` itself, then Prop. 4.7. ∎ ⟦c16:P4.8a–c⟧: at `κ_after = 3.3·10¹⁰`,
subtraction `4.0·10⁻⁵`, hyperbolic downdate `2.7·10⁻⁴`, refactor `1.5·10⁻¹⁰` (up to `2.7·10⁵`× accuracy loss); the
hyperbolic downdate was the least accurate in every ill-conditioned case tested [EMP-ours; no literature claim made].
Exact *unlearning* (DIRECTIVE: revising incorrect beliefs) therefore needs either the archive or a well-conditioned remainder.
**Memory (DIRECTIVE §6):** `(A,B)` costs `d(d+1)/2 + dk` floats: `d = 4096` → 8.4M floats (67 MB float64);
`d = 16384` → 134M (1.07 GB); `d = 65536` → 2.15·10⁹ (17.2 GB). Quadratic memory is the price of exact sufficiency
with dense features; block-diagonal (local) feature designs (Prop. 8.3, 7.2(b)) reduce it to `Σ_blocks d_b²`.

---------------------------------------------------------------------------------------------------------------------

## 5. Impossibility results and the preservation–revision trade-off

### 5.1 Finite persistent state

**Theorem 5.1 (information-theoretic limit) [THM-ours; Fano's inequality is classical].** Let `F_1..F_N` be independent,
each uniform on a set of size `M = 2^κ` (`κ` bits per fact). A learner sees them in any order and any number of times,
but between and after observations keeps a persistent state `S ∈ {0,1}^b` (all of it: parameters at their stored
precision, optimizer state, buffers, statistics). After the stream it answers queries `i ↦ F̂_i(S)` (possibly
randomised). Let `C` be the number of correct answers and `p_i = Pr[F̂_i ≠ F_i]`. Then
```
Σ_i [h(p_i) + p_i log₂(M−1)] ≥ Nκ − b,      E[C] ≤ (b + N)/κ,      Pr[C = N] ≤ 2^{b − Nκ}.
```
In particular a learner whose persistent state is smaller than the information content of the stream **cannot match
joint training** of any model that memorises the stream (e.g. a sufficiently large network trained on all `N` facts), and
the fraction of facts it can recall is at most `(b/N + 1)/κ` (sharper: the Fano curve below).
*Proof.* `I(F;S) ≤ H(S) ≤ b`. For independent `F_i`, `I(F;S) ≥ Σ_iI(F_i;S)` (chain rule and
`I(F_i;S|F_{<i}) = I(F_i; S,F_{<i}) ≥ I(F_i;S)`). Fano: `H(F_i|S) ≤ h(p_i) + p_i log₂(M−1) ≤ 1 + p_iκ`; with
`H(F_i|S) = κ − I(F_i;S)`, sum over `i`: `Σ(1 − p_i)κ ≤ N + b`, i.e. `E[C] ≤ (b+N)/κ`. `Pr[C=N]`: a deterministic decoder
recovers all facts for at most `2^b` of the `2^{Nκ}` equiprobable streams (randomised decoders are mixtures). ∎
Check ⟦c10:T5.1⟧ (`N = 400`, `κ = 8`): storing facts verbatim and a hash table with overwriting never exceed the Fano
bound (e.g. `b = 1600`: 200.9 and 173.9 vs bound 247.8). The time order is irrelevant: the bound applies to joint
training too *if the jointly trained model has only `b` bits*; the continual-specific content is that **all persistent
state across the stream counts**, including what a joint learner would discard.
**Representable states ≠ durable information (DIRECTIVE Part 3).** A `64×8` least-squares associative memory
(512 real parameters, i.e. 16 384 bits even at float32) recovered at most **1.0 bit per parameter** of mutual information about random key→value bits;
exact recall only up to `N = d` pairs ⟦c10:T5.1-illus⟧ [EMP-ours]. The binding constraint is interference (Thm 5.2),
not representational precision. Positive side: if the stream is generated by `m` mechanisms with total description length
`K` bits, `b ≥ K` suffices information-theoretically regardless of the number of tasks — growth can, in principle, track
mechanisms rather than experiences; Thm 5.1 shows it cannot do better than the stream's genuine novelty.

### 5.2 Fixed linear readout

**Theorem 5.2 (fixed `d` features cannot memorise more than `d` generic targets without interference) [THM-ours].**
Fixed `φ: 𝒳 → ℝ^d`, `n > d` facts with targets `Y ∈ ℝ^{n×k}`.
(a) `min_W ‖ΦW − Y‖_F² = ‖(I − Π_Φ)Y‖_F²`; for i.i.d. `N(0,σ²)` targets its expectation is `k(n − rank Φ)σ² ≥ k(n−d)σ²`.
(b) (sequential form) If `Φ_d` (first `d` facts) is invertible and fitted exactly, fitting fact `d+1` exactly forces an
old-output change `E = Φ_dΔW` with `‖E‖_F ≥ ‖r‖/‖c‖`, `r = y_{d+1} − Wᵀφ_{d+1}`, `c = Φ_d^{-T}φ_{d+1}`; equality is attained.
*Proof.* (a) least squares; `E‖(I−Π)Y‖² = σ²k·tr(I−Π)`. (b) the constraint is `cᵀE = rᵀ`; the minimum-norm solution
is `E = c rᵀ/‖c‖²`. ∎ ⟦c11:T5.2a–c⟧: `90.16 ± 0.31` vs `k(n−d) = 90`; attained bound 1.2115 = 1.2115; random
alternatives ≥ 4.4× larger.

### 5.3 Fixed-size nonlinear network

**Theorem 5.3 (a two-task sequence that no width-1 ReLU network can learn without forgetting) [THM-ours].**
Model `f(x) = a·relu(wx + b) + c` (any real `a,w,b,c`). Task 1: `{(−1,0), (0,1)}`; task 2: `{(1,0)}`. Every parameter
vector has, on the union, sum of squared errors `≥ ½` and maximum error `≥ ½`; in particular any parameter with task-2
error `< ½` has task-1 error `> ½`, although task 1 alone is fitted exactly (e.g. `f = relu(x+1)`). Both bounds are tight
(`f(x) = ½ − ½relu(−x)` has SSE exactly ½). A width-2 network fits the union exactly (`relu(x+1) − 2relu(x)`), so
expansion resolves the conflict.
*Proof.* `x ↦ a·relu(wx+b)+c` is monotone (composition of monotone maps; the sign of `a·w` fixes the direction). If
non-decreasing: `f(1) ≥ f(0)`, so `e₁ := |f(1)| ≥ f(0) ≥ 1 − e₀` with `e₀ = |f(0) − 1|`, giving `e₀ + e₁ ≥ 1`. If
non-increasing: `f(−1) ≥ f(0)`, so `e₋₁ ≥ 1 − e₀`. Either way two errors sum to `≥ 1`, so max `≥ ½` and SSE
`≥ min_{e+e'≥1}(e²+e'²) = ½`. If `e₁ < ½` in the non-decreasing case then `e₀ > ½`; in the non-increasing case
`max(e₋₁,e₀) ≥ ½`. ∎
⟦c11:T5.3⟧: over `2·10⁶` random parameter vectors and 300 Adam runs the minimum SSE and minimum max-error are both
0.500000; tightness and width-2 fit verified ⟦T5.3-tight, T5.3-exp⟧.

**Proposition 5.4 (generic targets are not interpolable by `P` parameters) [THM-ours].** If `θ ↦ F(θ) = f(X;θ) ∈ ℝ^{nk}`
is locally Lipschitz (any network with Lipschitz activations, including ReLU) and `nk > P`, then the set of target
vectors that can be fitted exactly has Lebesgue measure zero in `ℝ^{nk}`. *Proof.* A locally Lipschitz image of `ℝ^P`
(a countable union of compacts) has Hausdorff dimension `≤ P < nk`. ∎ So exact memorisation of more than `P/k` generic
real facts is impossible for a fixed-size network, continual or joint; continual learning inherits this as forced
interference. ⟦c11:P5.4⟧ (4 parameters, 6 random targets: best SSE ≥ 1.19 over 500 runs).

### 5.4 Contradiction: preservation versus revision

"Zero forgetting" is the wrong objective when new evidence contradicts old predictions. We separate two invariants:

**Definition 5.5.** A learner *retains evidence* if its state determines the joint (all-data) objective or posterior
under the declared model of the world (e.g. the sufficient statistics of §4). It *retains predictions* on `𝒳` if
`f_t = f_{t_0}` on `𝒳`. Evidence retention is the right invariant; prediction retention is only correct when the world
model says the old predictions are still optimal.

**Theorem 5.6 (contradiction trade-off) [THM-ours].**
(a) If an input `x` is observed with target `y₀` early and `y₁` later and the world is stationary with i.i.d. noise,
the Bayes/joint prediction is the (precision-weighted) average; any predictor `p` has
`(p−y₀)² + (p−y₁)² ≥ (y₁−y₀)²/2` with equality only at the mean. Prediction-retention (`p = y₀`) pays `(y₁−y₀)²` on the
new evidence. More generally, if `D_old` and `D_new` have conditional means `μ_old(x) ≠ μ_new(x)` on an overlap region
`𝒪`, any learner that had fitted `μ_old` on `𝒪` and retains its function there exactly has excess squared risk on
`D_new` of at least
`E_{x∼D_new}[1_𝒪 ‖μ_old(x) − μ_new(x)‖²]`.
(b) (Exponentially weighted RLS is exact.) The recursion `g = P_{t−1}z/(ρ + zᵀP_{t−1}z)`, `w_t = w_{t−1} + g(y − w_{t−1}ᵀz)`,
`P_t = (P_{t−1} − gzᵀP_{t−1})/ρ`, `P_0 = I/λ`, `w_0 = 0`, returns exactly `argmin_w Σ_i ρ^{t−i}(y_i − wᵀz_i)² + ρ^tλ‖w‖²`.
(c) (Optimal revision rate.) In the local-level model `w_t = w_{t−1} + η_t` (`Var = q`), `y_t = w_t + ε_t` (`Var = r`),
the EWMA estimator with factor `ρ` has stationary mean-squared error
```
MSE(ρ) = r(1−ρ)/(1+ρ)  +  q ρ²/(1−ρ²).
```
If `q = 0` (stationary truth) `MSE` is strictly decreasing in `ρ` and no forgetting (`ρ → 1`, joint averaging) is
optimal; if `q > 0` the optimum `ρ*` is strictly inside `(0,1)`; and `ρ* = 1 − K_ss`, `MSE(ρ*) = P_ss` where `K_ss`,
`P_ss` are the steady-state Kalman gain and posterior variance — i.e. the optimal forgetting is the Bayes filter for the
declared drift model.
*Proof.* (a) Minimise the quadratic; for the general statement, exact retention fixes `f = μ_old` on `𝒪`, and the
excess risk of predicting `μ_old` under `D_new` is the stated integral (bias–variance decomposition of squared loss).
(b) Weighted normal equations `A_t = ρA_{t−1} + zzᵀ`, `B_t = ρB_{t−1} + zy`, `A_0 = λI`; Sherman–Morrison on `ρA_{t−1} + zzᵀ`.
(c) `ŵ_t − w_t = (1−ρ)Σ_jρ^jε_{t−j} − Σ_{j≥0}ρ^{j+1}η_{t−j}` (rearranging `w_{t−k} − w_t = −Σ_{j<k}η_{t−j}`); the two
sums are independent with variances `r(1−ρ)²/(1−ρ²)` and `qρ²/(1−ρ²)`. For `q = 0`, `d/dρ[(1−ρ)/(1+ρ)] < 0`. For `q > 0`
the second term `→ ∞` as `ρ → 1` and `MSE(0) = r` while `MSE'(0) = −2r < 0`, so the minimiser is interior. The steady-state
KF for this model is a linear time-invariant filter `ŵ_t = (1−K)ŵ_{t−1} + Ky_t`, i.e. an EWMA with `ρ = 1 − K`, and it is
MSE-optimal among all linear estimators, hence among EWMAs; its error variance is `P_ss`. ∎
Checks ⟦c12⟧: EW-RLS = weighted ridge to `1.9·10⁻¹³` ⟦T5.5a⟧; MSE formula vs Monte Carlo within 1.3% ⟦T5.6b⟧; `q=0`
monotone ⟦T5.6c0⟧; `ρ* = 0.904875 = 1 − K_ss`, `MSE(ρ*) = P_ss = 0.095125` ⟦T5.6c, T5.6d⟧.

**Proposition 5.7 (discount the data, not the prior) [THM-ours].** In (b) the prior is discounted too: `A_t` has
curvature `ρ^tλ → 0` in directions not excited recently ("covariance wind-up"), so the solution becomes ill-posed and the
`P`-form blows up. Using `A_t = ρA_{t−1} + (1−ρ)λI + zzᵀ` (equivalently `λI + Σρ^{t−i}zzᵀ` with undiscounted prior) keeps
`A_t ⪰ λ(1 − ρ^t) I + ρ^tλI = λI`. This update is not rank-one (Sherman–Morrison does not apply) but is trivial in the
statistics form. *Proof.* Induction. ∎ ⟦c08:P5.6-windup⟧: curvature in unexcited directions `3.9·10⁻¹⁵` (exact value
`ρ^T = 4.8·10⁻²⁷`, floored by rounding) vs exactly 1.000 with the undiscounted prior.

**Consequences.** (i) The retention target for CAM should be *evidence* (statistics/posterior, raw experience archive),
with predictions allowed to change as the declared world model dictates. (ii) Forgetting must be measured against the
joint/Bayes reference `F^J` (Def. 0.1(e)) whenever ground truth can change; measuring against an old snapshot penalises
correct revision. (iii) The revision rate is a model parameter (`q/r`), estimable from data; a single fixed rule cannot be
optimal for both stationary and drifting mechanisms (Thm 5.6(c)). (iv) Revising a belief is not catastrophic forgetting
only if the revision is *caused by contradicting evidence on the same inputs/mechanism*; changes on inputs with no new
evidence are forgetting.

### 5.5 Certifying "nines"

**Proposition 5.8 (statistical certification of tiny failure probabilities) [THM-ours; elementary].** To certify
`Pr[failure] ≤ p` with confidence `1−δ` from i.i.d. trials with zero observed failures one needs
`n ≥ ln(1/δ)/(−ln(1−p)) ≈ ln(1/δ)/p` trials. *Proof.* If the true failure probability is `p`, `Pr[0 failures in n] =
(1−p)^n`; requiring this `≤ δ` gives the bound. ∎ For 12 nines (`p = 10⁻¹²`, `δ = 0.05`): `n ≈ 3.0·10¹²` failure-free
trials ⟦c10:P5.8⟧. Twelve-nines retention (DIRECTIVE Part 3) is therefore only claimable through **architectural
invariants** (Thm 2.1, 2.3, 3.4 with explicit conditions), never from benchmark accuracy; and the invariant must include
the floating-point environment (R6) if the claim is bitwise.

---------------------------------------------------------------------------------------------------------------------

## 6. Adaptive optimisers and protected subspaces

Let `𝒜` be the allowed subspace (e.g. `null(Φ_old)` columnwise, `𝒮` of Thm 3.4, or `null(J)`), `Π` its orthogonal
projector, `U` an orthonormal basis of `𝒜^⊥` (protected directions), `Π = I − UUᵀ`. The invariant we need is
`θ_t − θ* ∈ 𝒜` for all `t` (then Thm 2.1/3.4 give exact retention, Prop. 2.4 first-order retention).

**Theorem 6.1 (gradient projection survives a preconditioner iff it commutes) [THM-ours].** Let `D` be symmetric.
`DΠg ∈ 𝒜` for all `g` **iff** `DΠ = ΠD`. For diagonal `D` with pairwise distinct entries this holds iff `Π` is diagonal,
i.e. `𝒜` is spanned by coordinate axes (a parameter mask). For a layer with Kronecker-factored step
`ΔW = −L G R` (`L` invertible, `R` symmetric) and input-side constraint `ΔW = ΔWΠ_in`, the projected step `L(GΠ_in)R`
is feasible for all `G` iff `RΠ_in = Π_inR`; the output-side factor `L` is unconstrained.
*Proof.* `DΠg ∈ 𝒜 ∀g` ⇔ `ΠDΠ = DΠ`; transposing (symmetry) gives `ΠDΠ = ΠD`, hence `DΠ = ΠD`; the converse is
immediate. A matrix commuting with a diagonal matrix with distinct entries is diagonal; a diagonal projector is a
coordinate projector. Kronecker: `(LGΠ_inR)U_in = 0 ∀G` ⇔ (L invertible) `Π_inRU_in = 0` ⇔ `R` maps `range(U_in)` into itself ⇔
(symmetric `R`) `R` commutes with `Π_in`. ∎
Adam's `D_t = diag(1/(√v̂_t + ε))` changes every step and generically has distinct entries, so projecting the raw
gradient keeps Adam inside a general subspace only by accident. Counterexample: `𝒜 = span{(1,−1)}`, `g ∈ 𝒜`,
`D = diag(1,2)`: `Dg = (1,−2) ∉ 𝒜`. ⟦c13:T6.1-adam, T6.1-comm⟧: linear model, old outputs drift 0.93 under Adam with
projected gradients; `‖DΠ − ΠD‖ = 0.75` for the subspace projector, `0` for a mask. (The Kronecker statement is proved
but not numerically checked.)

**Proposition 6.2 (stale momentum leaks a closed-form amount) [THM-ours].** Heavy-ball momentum
`m_t = μm_{t−1} + g_t`, `Δθ_t = −ηm_t`, with projected gradients `g_t ∈ 𝒜` for `t > t_0` (e.g. after a task boundary at
which the protected set grew). Then the protected component of the total displacement is
`UUᵀ(θ_∞ − θ_{t_0}) = −η μ/(1−μ) · UUᵀm_{t_0}`. *Proof.* `UUᵀm_t = μ^{t−t_0}UUᵀm_{t_0}`; sum. ∎ ⟦c13:P6.2b⟧ (formula
error `2·10⁻¹³`; old-output drift 0.032 in ⟦P6.2⟧). Fix: project the momentum buffer at every change of `Π`
(`m ← Πm`); for heavy ball with projected gradients that restores the invariant.

**Proposition 6.3 (weight decay breaks protection in two ways) [THM-ours + CODE].** (a) Coupled L2 inside the optimizer
adds `λθ` to the gradient *after* any user-side projection (`grad = grad.add(param, alpha=weight_decay)`
[CODE torch/optim/adam.py:428 @torch 2.14.1+cpu]), leaking `λ(I−Π)θ`. (b) Decoupled decay multiplies all parameters by
`(1 − ηλ)` (`param.mul_(1 - lr * weight_decay)` [CODE torch/optim/adam.py:419 @2.14.1]; AdamW [PR: Loshchilov & Hutter,
ICLR 2019]), shrinking the protected component geometrically (Prop. 1.6(b)). Correct forms: decay only `Πθ` (or
`Π(θ − θ_anchor)`). ⟦c13:P6.3-l2, P6.3-w⟧: drift 0.81 and 0.97.

**Theorem 6.4 (project the final displacement) [THM-ours].** For any optimizer producing a proposed step `δ_t`
(from any internal state), the update `θ_t = θ_{t−1} + Πδ_t` keeps `θ_t − θ* ∈ 𝒜` for all `t`. If additionally the
gradient fed to the optimizer is projected and the optimizer step is `δ = −ηDΠg` with `D ⪰ 0`, the applied step
`−ηΠDΠg` is a descent direction: `gᵀ(−ηΠDΠg) = −η(Πg)ᵀD(Πg) ≤ 0`, strictly if `D ≻ 0` and `Πg ≠ 0`.
*Proof.* `𝒜` is a linear subspace and each increment lies in it; the descent identity uses `Π = Πᵀ`. ∎
Cost per step: one projection — `O(P·r)` flops and `P·r` memory for an explicit basis of `r` protected directions
(OGD form), `O(Σ_ℓ o_ℓd_ℓr_ℓ)` flops and `Σ_ℓ d_ℓr_ℓ` memory for layer-wise input bases; optimizer state unchanged.
The effective preconditioner becomes `ΠDΠ` (singular on `𝒜^⊥`), which is the intended semantics. ⟦c13:T6.4, T6.4b⟧:
SGD, momentum, Adam, Adam+L2 and AdamW all drift `< 2·10⁻¹⁵` with final-displacement projection (new-task losses
1.334–1.343 vs 1.340 for projected SGD); ⟦c07:T6.3-gpm⟧ the same for layer-wise projection in a 3-layer MLP.

**Proposition 6.5 (masks are compatible with Adam only if the parameter is excluded entirely) [THM-ours + CODE].**
Coordinate masks commute with diagonal preconditioners (Thm 6.1), but zeroing the gradient of "frozen" coordinates does
not freeze them when Adam has non-zero moments from earlier training (`m_t = β₁m_{t−1}` keeps moving them) or when
weight decay is on. In torch, parameters whose `.grad is None` are skipped entirely, including decay
[CODE torch/optim/adam.py:151 `if p.grad is not None:` @2.14.1]. ⟦c13:P6.5a⟧: zeroed-gradient coordinates moved by 0.11;
⟦P6.5b⟧ `grad = None`: bitwise frozen.

---------------------------------------------------------------------------------------------------------------------

## 7. Expandable analytic representations (DIRECTIVE §9)

Setting: analytic head on features `z = [φ_o(x); φ_n(x)]`, `φ_o ∈ ℝ^{d_1}` present from the start, `φ_n ∈ ℝ^{d_2}` introduced
at time `t_0`. Joint ridge over **all** history uses
```
A = [[A11, A12],[A21, A22]] = λI + Σ_{all i} z_iz_iᵀ,   B = [B1; B2] = Σ_{all i} z_iy_iᵀ,
```
and `A21 = Σ φ_nφ_oᵀ`, `A22 − λI = Σ φ_nφ_nᵀ`, `B2 = Σ φ_ny ᵀ` contain **pre-`t_0`** terms `C = Σ_{i<t_0}φ_n(x_i)φ_o(x_i)ᵀ`,
`G = Σ_{i<t_0}φ_nφ_nᵀ`, `H = Σ_{i<t_0}φ_n y_iᵀ` that the old statistics `(A11, B1)` do not contain.

**Theorem 7.1 (zero-padding is not joint training: explicit counterexample) [THM-ours].** `d_1 = d_2 = 1`, `λ → 0`.
Before `t_0`: one sample `z = (1,1)`, `y = 2`; after: `z = (0,1)`, `y = 1`. Joint: `w = (1,1)` (both samples fitted).
Zero-padded statistics (pre-`t_0` contributes only `A11 = 1`, `B1 = 2`): `w = (2,1)`, whose prediction on the **old**
sample is 3 instead of 2 — zero-padding damages old knowledge, it does not merely fail to improve it. ⟦c14:T7.1⟧.

**Theorem 7.2 (exact semantics of zero-padding) [THM-ours].**
(a) The zero-padded solution is *exactly* the joint ridge solution on the counterfactual history in which
`φ_n(x_i) := 0` for all `i < t_0`.
(b) If `φ_n(x_i) = 0` for every `i < t_0` (new features vanish on all historical inputs — local/sparse features for a
newly visited region), zero-padding equals true joint training for all targets.
(c) If the historical new-feature matrix is not in the column span of the historical old-feature matrix
(`col(Φ_{n,pre}) ⊄ col(Φ_{o,pre})`), there exist targets (supported on pre-`t_0` samples) for which zero-padding and joint
training differ.
(d) If `Φ_{n,pre} = Φ_{o,pre}T` for some matrix `T` (new features are linear functions of old features *on the
history*), the missing statistics are exactly computable without any archive: `C = Tᵀ(A11_pre − λI)`,
`G = Tᵀ(A11_pre − λI)T`, `H = TᵀB1_pre`.
*Proof.* (a) The padded statistics are literally those of the counterfactual data. (b) Then `C = G = H = 0`.
(c) Pick `Y_pre ∈ ker(Φ_{o,pre}ᵀ) \ ker(Φ_{n,pre}ᵀ)` (exists because `ker(Φ_{o,pre}ᵀ) = col(Φ_{o,pre})^⊥ ⊄ col(Φ_{n,pre})^⊥`)
and zero targets after `t_0`. Padded: `B = 0` ⇒ `w = 0`. Joint: `B = [0; Φ_{n,pre}ᵀY_pre] ≠ 0` ⇒ `w = A^{-1}B ≠ 0`.
(d) Substitute `φ_n = Tᵀφ_o` in the sums. ∎ ⟦c14:T7.2a–c⟧ (padded = counterfactual joint to `9·10⁻¹⁷`; ≠ true joint by
0.11; exact when new features vanish on history).

**Theorem 7.3 (without restrictions on future features, exactness requires the archive) [THM-ours].** Suppose the
learner must, for every admissible future feature `φ_n` and every future data stream, return the joint ridge solution.
Assume the admissible class contains all indicators `1_S` of Borel sets, and that for every `S` there are inputs outside
`S` whose old features span `ℝ^{d_1}` (mild richness of the input space). Then the learner's state must determine the
multiset of historical inputs `{x_i}_{i<t_0}` (and the target sums `H(S)` on every set) — i.e. it must store the
history up to order.
*Proof.* Fix `S`, `φ_n = 1_S`, and a future consisting of `M` copies of each of `d_1` inputs outside `S` whose old features
span `ℝ^{d_1}`, all with target 0, plus `m` copies of a point `x* ∈ S` with target `y*`. As `M → ∞` the joint ridge
solution has `W1 → 0` and `w2 → w(m) = (H(S) + my*)/(λ + G(S) + m)`, with `G(S) = #{i<t_0 : x_i ∈ S}`,
`H(S) = Σ_{x_i∈S}y_i` (the heavy zero-target points pin `W1`; with `W1 = 0` the problem in `w2` is scalar). The learner
returns the exact joint solution for every `M`, so its state determines the limit `w(m)`; two values of `m` determine
`G(S)` and `H(S)`. As `S` ranges over Borel sets, `G` is the counting measure of the history, which determines the
multiset. ∎ (By Thm 5.1, the state must then grow with the entropy of the history.)

**Theorem 7.4 (backfill + block-Cholesky extension is exact; cost) [THM-ours; block Cholesky is classical].** If the
historical inputs are archived, one pass computes `C, G, H` (cost `N_pre·(c_{φ_n} + d_2d_1 + d_2² + d_2k)`, where
`c_{φ_n}` is the cost of evaluating the new features). Given `A11 = L11L11ᵀ`, set `L21 = A21L11^{-T}`,
`L22L22ᵀ = S := A22 − L21L21ᵀ = A22 − A21A11^{-1}A12` (Schur complement, PD); then `L = [[L11,0],[L21,L22]]` is the
Cholesky factor of `A` and `W2 = S^{-1}(B2 − A21A11^{-1}B1)`, `W1 = A11^{-1}(B1 − A12W2)` is the joint solution. Extension
cost `O(d_1²d_2 + d_1d_2² + d_2³)` vs `O((d_1+d_2)³)` for refactorisation (4× fewer flops at `d_1 = 1000, d_2 = 100`;
21× at `d_1 = 4000, d_2 = 64`); memory `O((d_1+d_2)²)` plus the archive `O(N_pre·dim x)`.
*Proof.* Multiply out `LLᵀ`; `S ≻ 0` as a Schur complement of a PD matrix; block elimination. ∎ ⟦c14:T7.4⟧ (`1.4·10⁻¹⁷`).

**Theorem 7.5 (pre-declared reservoir: exact expansion without archive) [THM-ours].** If a reservoir `ψ(x) ∈ ℝ^D` is
tracked from `t = 0` with `S = Σψψᵀ`, `S_y = Σψyᵀ`, then for *any* feature set chosen later as `z = Mψ` (selection,
linear combination, or growth by appending rows of `M`) the joint statistics are exactly `A = λI + MSMᵀ`, `B = MS_y`.
Cost `O(D²)` memory and `O(D²)` per sample. *Proof.* Linearity of the sums. ∎ ⟦c14:T7.5⟧. This is Thm 7.2(d) with the
tracked superset `ψ`; it buys exact expandability at quadratic cost in the reservoir size and limits expressivity to
`span(ψ)` — e.g. a large fixed random nonlinear feature bank. It is the exact form of "fixed-size analytic memory with
high-dimensional random features" (DIRECTIVE Part 3).

**Proposition 7.6 (immutable feature groups with independent heads / stagewise residual fitting) [THM-ours].**
Freeze the old head `W1^o` and fit the new head on residuals: `W2^s = argmin_{W2} J(W1^o, W2)`. This is exactly one block-
coordinate step on the joint objective. Its suboptimality is
`J(W1^o, W2^s) − J(W*) = tr(δ1ᵀ S11 δ1)`, `δ1 = W1^o − W1*`, `S11 = A11 − A12A22^{-1}A21`;
it equals joint training iff `δ1 = 0`, which for `W1^o = A11^{-1}B1` holds iff `A12W2* = 0` (sufficient: `A12 = 0`,
empirically orthogonal feature groups). Retention semantics: the old group's *contribution* is preserved exactly, but
the total prediction on an old input changes by `W2ᵀφ_n(x)`, which is zero for all old inputs iff `φ_n` vanishes on
them. *Proof.* `J(W) = J(W*) + tr((W−W*)ᵀA(W−W*))`; minimising over `δ2` leaves the Schur complement; block normal
equations. ∎ ⟦c14:T7.6a, T7.6b⟧ (gap formula to `10⁻⁸`; equality with orthogonal groups to `7·10⁻¹⁸`). In the online
version (old head fit on pre-`t_0` data only, residual head on post-`t_0` data) the objective is
`Σ_{i≥t_0}‖y_i − W1^{oᵀ}φ_o − W2ᵀφ_n‖² + λ‖W2‖²`: exact for that objective, not for the joint one.

**Proposition 7.7 (bounded approximations) [THM-ours, + THM-src for the sketch bound].**
(a) *Subsampled archive.* Keep `m` uniformly sampled historical inputs; estimate `Ĉ = (N/m)Σ_{j∈sample}φ_nφ_oᵀ` (same
for `G, H`). These are unbiased with `E‖Ĉ − C‖_F² ≤ N²R⁴/m` if `‖φ‖ ≤ R` (similarly `N²R²Y²/m` for `H`), so by Markov,
with probability `≥ 1−δ`, `‖ΔA‖_F ≤ NR²√(3/(mδ))`, and Prop. 4.7 bounds the solution error; with `A ⪰ Nσ_min I` the
relative error is `O(R²/(σ_min√(mδ)))`, independent of `N`. *Proof.* Variance of a sample mean of `m` i.i.d. draws from
the `N` summands; Markov; Prop. 4.7. ∎ ⟦c14:P7.7⟧: median relative error 0.74, 0.32, 0.11, 0.064 for
`m = 100…6400`, fitted slope −0.61 (pre-asymptotic, consistent with the `m^{-1/2}` bound).
(b) *Sketched reservoir.* For a pre-declared `ψ`, a Frequent-Directions sketch `B_ℓ` with `ℓ` rows satisfies
`‖ΨᵀΨ − B_ℓᵀB_ℓ‖₂ ≤ ‖Ψ − Ψ_k‖_F²/(ℓ − k)` for any `k < ℓ` [THM-src: Ghashami, Liberty, Phillips, Woodruff 2015,
abstract], which plugs into Prop. 4.7 (deterministic guarantee; memory `O(ℓD)` instead of `O(D²)`). Not numerically
checked here.
(c) *Versioned migration.* Train a new version `v2` (new features) exactly on the archive (Thm 7.4, exact for `v2`'s joint
objective) or approximately; keep `v1` immutable. The guarantee for `v1` is the retention invariant (Thm 2.3) *as a
snapshot*; end-to-end access to `v1`'s behaviour exists only while the router can still select `v1` (R3). Switching
traffic to `v2` is a replacement whose retention of `v1`'s competences is an empirical regression result on the evaluated
inputs (bounded statistically by Prop. 5.8), not a theorem.

**Table 7.8 (guarantee classes for expanding analytic representations).**

| method | guarantee | extra storage | condition |
|---|---|---|---|
| zero-padding | exact joint **iff** new features vanish on history (7.2b); otherwise exact for a counterfactual objective (7.2a), can damage old predictions (7.1) | none | — |
| new features = linear map of tracked features on history | exact (7.2d, 7.5) | `O(D²)` reservoir stats | features chosen inside `span(ψ)` |
| archive backfill + Schur/block-Cholesky | exact (7.4) | archive `O(N)` | archive complete and features recomputable |
| unrestricted future features | exactness ⇒ archive necessary (7.3) | `Ω(N)` | — |
| immutable groups + residual heads | exact for block-coordinate objective; joint iff `A12W2* = 0`; old predictions exact iff `φ_n = 0` on old inputs (7.6) | none | — |
| subsampled archive / sketches | approximation bound `O(m^{-1/2})` (prob.) / deterministic FD bound (7.7a,b) | `O(m)` / `O(ℓD)` | bounded features |
| versioned migration | exact for frozen snapshot; switching is empirical (7.7c) | both versions | router keeps old version selectable |

---------------------------------------------------------------------------------------------------------------------

## 8. Reinforcement learning specifics

Setting: tasks `k = 1..K` share states, actions and **transition kernel** `P(s'|s,a)` (stationary mechanisms) and differ
in rewards `r_k`; task `k`'s data come from occupancy `d_k` of the behaviour used while learning `k`.

**Theorem 8.1 (world-model objectives are task-invariant; value objectives are not) [THM-ours].**
(a) Let `ℓ` be a strictly proper scoring rule for the next-state distribution (e.g. log-loss) — or squared loss for the
conditional mean of a fixed embedding `e(s')`. The task-`k` population objective
`L_k(θ) = E_{(s,a)∼d_k}E_{s'∼P(·|s,a)}ℓ(P_θ(·|s,a), s')` is minimised by any `θ` with `P_θ = P` on `supp d_k`. If the
model class is realisable (`P_{θ_true} = P` everywhere), then `θ_true ∈ ∩_k argmin L_k` and `θ_true` minimises
`Σ_kw_kL_k` for **every** weighting `w ≥ 0`: the shared-multitask assumption of ICL [THM-src: Peng et al. 2023,
Assumption 1] holds automatically, and the visitation shift between tasks changes *where* the model is accurate, never
*what* the optimum is.
(b) For a linear-Gaussian world model on fixed features `φ(s,a)` (or tabular counts, a special case), the joint fit over
all tasks' transitions is computed exactly by sufficient statistics irrespective of which task produced which transition
(Thm 4.1); planning with each task's reward recovers that task's value on demand, so nothing task-specific must be
retained except the reward model.
(c) The optimal action values `Q*_k` depend on `r_k`; for any single unconditioned function `Q`,
`max_k ‖Q − Q*_k‖_∞ ≥ ½ max_{j,k}‖Q*_j − Q*_k‖_∞`, attained by the midpoint for two tasks. Shared value learning therefore
faces *conflicting targets* (the ICL assumption fails), and a task-conditioned `Q_k` can use another task's data only by
relabelling it with `r_k` — a model-based computation.
*Proof.* (a) For each `(s,a)`, strict propriety makes `P(·|s,a)` the unique minimiser of the inner expectation (for
squared loss, `E[e(s')|s,a]`); the outer expectation is a non-negative combination. (b) Thm 4.1; the data enter only through
`Σφφᵀ`, `Σφe(s')ᵀ`. (c) Triangle inequality: `‖Q*_j − Q*_k‖ ≤ ‖Q − Q*_j‖ + ‖Q − Q*_k‖`. ∎
⟦c15:T8.1a, T8.1b, P8.2⟧: on a 12-state, 3-action MDP with 4 reward tasks and task-specific ε-greedy visitation, the
sequential count model equals the pooled model exactly; planning on it solves all 4 past tasks (relative value gap 0.000);
the best shared `Q` is 4.49 from each task's `Q*`. The FTL online world model of Liu et al. (ICML 2025) — a shallow model
learned online and planned with MPC, "immune to forgetting by construction" with a regret bound — is an instance of (b)
[PR: Liu, Fu, Du, Lee, Lin 2025; abstract read]. Successor features address the same "dynamics shared, rewards change"
setting by decoupling dynamics from rewards in the value representation [PR: Barreto et al., NIPS 2017; abstract read].

**Proposition 8.2 (misspecification turns visitation shift into forgetting by dilution; locality removes it)
[THM-ours].** If the model class is misspecified, `argmin Σ_kw_kL_k` depends on `w`, so accumulating task-2 data moves the
fit in task-1's region although the joint objective is computed exactly. If the features are *local* — supported on the
cells of a partition of the state–action space, `φ(s,a) = Σ_c 1[(s,a) ∈ c]φ_c(s,a)` — the statistics are block-diagonal
and the fit on each cell depends only on that cell's data: no dilution. *Proof.* Block-diagonal `A`, `B` decouple. ∎
⟦c15:P8.3⟧: a global quadratic model of `s' = sin(1.5s)` fitted on `s < 0` has task-1-region error 0.024, which grows to
1.18 (49×) after task-2 data on `s ≥ 0`; local features: unchanged to `10⁻¹³`.

**Proposition 8.3 (bootstrapping propagation) [THM-ours].** Policy evaluation `V = r_π + γP_πV` on `S = S_1 ∪ S_2`. If the
values on `S_2` change by `δ` (e.g. overwritten while learning another task in a shared approximator) and `V_{S_1}` is
re-solved, then `‖ΔV_{S_1}‖_∞ ≤ γp/(1 − γ + γp)·‖δ‖_∞ ≤ γ‖δ‖_∞`, `p = max_{s∈S_1}P_π(S_2|s)`; the change reaches every
state of `S_1` from which `S_2` is reachable — including states whose own parameters were untouched.
*Proof.* `ΔV_1 = (I − γP_11)^{-1}γP_12δ`; let `x = (I−γP_11)^{-1}γP_12 1`; it satisfies `x = γP_12 1 + γP_11x`; at the
maximising state `s`, `M := max x ≤ γp_s + γ(1−p_s)M`, so `M ≤ γp_s/(1 − γ + γp_s)`, increasing in `p_s`. ∎ ⟦c15:P8.4⟧
(worst over 2000 perturbations 0.775 ≤ bound 0.823).

**Proposition 8.4 (TD fixed points and the data distribution) [THM-ours].** Linear TD on features `Φ` with state
weighting `D` has fixed point `θ_D` solving `ΦᵀD(Φ − γP_πΦ)θ = ΦᵀDr_π`. If `V^π ∈ col(Φ)` (realisable), then
`Φθ_D = V^π` for every `D` for which the system is non-singular; if not realisable, `θ_D` depends on `D`. So continual
changes of the visitation distribution move a misspecified value function even on states whose data did not change.
*Proof.* `V^π = Φθ*` satisfies the Bellman equation, hence `ΦᵀD(Φθ* − γP_πΦθ* − r_π) = 0` for every `D`. ∎
⟦c15:P8.5⟧ (realisable: `D`-difference `2.4·10⁻¹⁴`; misspecified: 1.33).

**Proposition 8.5 (zero-parameter-change forgetting in RL) [THM-ours].** See Prop. 1.8(b),(c); checks ⟦c15:P1.8b⟧
(frozen low-level controller, changed selector → task-1 return changes) and ⟦c15:P1.8c⟧ (frozen value estimate becomes
wrong for the changed policy).

**Why world models are the natural carrier of cumulative knowledge (summary of 8.1–8.4).** Under stationary mechanisms
the transition model's target is the same for all tasks (8.1a), its joint objective is exactly accumulable (8.1b), and
locality prevents dilution (8.2); values and policies have task-dependent targets (8.1c), bootstrapped coupling (8.3) and
distribution-dependent fixed points (8.4). Caveats: (i) non-stationary mechanisms bring back §5.4 (revision with a declared
drift model); (ii) model errors compound in planning — we have not derived a horizon bound here [HYP: standard
simulation-lemma-type bounds apply; not re-sourced]; (iii) partial observability makes the "state" a learned belief, whose
encoder is a shared representation subject to §1.2 drift.

---------------------------------------------------------------------------------------------------------------------

## 9. What is achievable — compact table

| setting | exact retention possible? | of what | persistent storage | growth | key results |
|---|---|---|---|---|---|
| fixed features, squared loss (ridge / linear-Gaussian) | **yes**: incremental = joint, any order | evidence (joint objective); predictions follow the joint optimum | `d(d+1)/2 + dk + 1` | none | 4.1, 4.3, 4.7 |
| same, prediction retention (null-space) | yes on `span(old features)` | old predictions | `d²` (cov.) or `d·r` (basis) | none until `rank = d`; then expansion (`rank` of unexplained residual) | 2.1, 3.2, 3.3 |
| exponential family, conjugate Bayes | yes | posterior | `dim T(x) + 1` | none | 4.2 |
| non-quadratic GLM (logistic) | only by storing the data | joint optimum | `Θ(n·d)` (unsigned multiset + sum) | linear in data | 4.4, 4.5 |
| isolated module under invariant R1–R5 (+R6 bitwise) | yes | module outputs, end-to-end only with routing guarantee | the module + its dependency closure | per allocated module | 2.3, 1.5 |
| feed-forward net, finite stored inputs, layer-wise projection of the **final** displacement | yes, on stored inputs only | old outputs | `Σ_ℓ d_ℓ r_ℓ` | none; layer 1 saturates after `d_0+1` inputs → expansion | 3.4, 3.5, 6.4 |
| nonlinear net, Jacobian/OGD null-space | **no** (first order only; total failure possible) | — | `P·r` | — | 2.4, 2.6 |
| nonlinear net, re-linearised projection with stored inputs | up to `O(η)`; exact in the flow limit | old outputs on stored inputs | stored inputs | none | 2.5, 2.7 |
| analytic net (tanh/GELU/softmax/LN), open input region | **impossible** unless the function is unchanged everywhere (approximate possible) | — | — | — | 2.8 |
| ReLU / hard-gated net, region with certified inactive units or margins | yes, bitwise on the certified region | old outputs on region | new units | per novel region | 2.9, 1.5b |
| expandable analytic features | exact with archive backfill, or with features inside a pre-declared reservoir, or when new features vanish on history; otherwise approximate/empirical | joint objective | archive `O(N)` / `O(D²)` / none | features | 7.1–7.8 |
| RL world model, stationary dynamics, realisable or local features | yes (joint fit exact; ICL assumption holds) | mechanism knowledge; values recomputed by planning | `O(d²)` / counts | none / per novel region | 8.1, 8.2 |
| RL shared unconditioned value/policy across reward tasks | **no** (conflicting targets) | — | — | — | 8.1c, 8.3, 8.4 |
| `N` independent random facts | only if persistent state `b ≥ N·κ` | — | `≥ N·κ` bits | **linear in N** (unavoidable) | 5.1 |
| more than `d` generic targets on fixed `d` features / > `P/k` on a `P`-param net | **no** (forced interference) | — | — | expansion required | 5.2–5.4 |
| contradictory / drifting truth | prediction retention is the **wrong objective**; evidence retention + Bayes revision exact for linear-Gaussian with declared drift | posterior | `O(d²)` | none | 5.6, 5.7 |
| claims of `1 − 10⁻¹²` retention | only via invariants above; statistically needs `~3·10¹²` failure-free trials | — | — | — | 5.8 |

---------------------------------------------------------------------------------------------------------------------

## 10. Implications for architecture choice

1. **Exactness comes from linear structure over frozen inputs, or from isolation — not from projecting gradients in
   shared nonlinear weights.** OGD-type projections are first-order (Prop. 2.4); in our checks they erased the old task
   (drift 1.11–1.97) while satisfying the first-order constraint to `10⁻¹⁵`. Layer-wise input-space projection *is*
   exact on stored inputs (Thm 3.4) — but only with complete bases, frozen normalisation, final-displacement projection,
   and it saturates fast.
2. **Protected nonlinear computation needs non-analytic structure.** Smooth nets (tanh/GELU/softmax/LayerNorm) cannot
   exactly preserve an input region while learning anything (Thm 2.8); certified-inactive ReLU units and hard gates with
   certified margins can (Prop. 2.9, 1.5b). Soft mixtures of experts violate retention when experts are added
   (Prop. 1.5a).
3. **Analytic heads over fixed (possibly huge random) features are the exact core** (Thm 4.1), with quadratic memory
   (`d = 65 536` → 17 GB float64) and exactness only for quadratic/Gaussian objectives (Prop. 4.5 rules out logistic).
   Accumulate in float64/compensated, solve by Cholesky/QR, never naive `P`-form RLS in float32 (⟦c08⟧).
4. **Growing features without an archive is exact only if new features vanish on history (local/sparse features) or lie
   in the span of tracked features (reservoir)** (Thm 7.2, 7.5); otherwise exactness provably requires the archive
   (Thm 7.3). Zero-padding can damage old predictions (Thm 7.1). This strongly favours *local* feature expansion
   (features supported on newly visited regions), which also makes covariance blocks sparse (Prop. 8.2) and preserves
   old predictions exactly (Prop. 7.6).
5. **Optimisers:** project the final displacement (Thm 6.4); reset/project momentum at boundaries; exclude protected
   parameters entirely (`grad=None`, no decay) rather than zeroing gradients (Prop. 6.5).
6. **The retention invariant must cover preprocessing, normalisation statistics, routers, aggregation and numerics**
   (Thm 2.3); bitwise claims must pin batch shape and kernels (⟦c04:T2.3-d⟧).
7. **RL:** put cumulative knowledge into world models of stationary mechanisms (exact statistics, task-invariant optimum,
   local features against dilution) and compute values by planning per task (Thm 8.1); do not rely on a shared value
   function to retain multiple tasks.
8. **Revision:** retain evidence, not predictions; carry an explicit drift model; measure forgetting against the
   joint/Bayes reference (Thm 5.6, Def. 0.1e).
9. **Limits:** independent facts force linear growth of persistent state (Thm 5.1); fixed capacity forces interference
   beyond `d` (linear) or `P/k` (nonlinear) generic targets (Thm 5.2–5.4); expansion should be sized by the rank of the
   unexplained residual (Thm 3.3b); "nines" only through invariants (Prop. 5.8).

---------------------------------------------------------------------------------------------------------------------

## 11. Sources actually fetched (title / authors / year / venue as read on the fetched page)

* Peng, Giampouras, Vidal. *The Ideal Continual Learner: An Agent That Never Forgets.* ICML 2023, PMLR 202:27585–27610.
  Fetched proceedings page and the arXiv 2305.00316 HTML (ar5iv); read Def. 1, Assumption 1, Prop. 1–6, §3.1.2, §3.2.2,
  limitations. [PR]
* Knoblauch, Husain, Diethe. *Optimal Continual Learning has Perfect Memory and is NP-hard.* arXiv 2006.05188 (comments:
  accepted at ICML 2020). Fetched abstract and ar5iv HTML; read Def. 5, 7, 11, Thm 1, Thm 2, Cor. 2. [PR per comments]
* Farajtabar, Azizan, Mott, Li. *Orthogonal Gradient Descent for Continual Learning.* arXiv 1910.07104 (2019; no venue on
  the fetched page). Read §3 (stored logit gradients, Gram–Schmidt projection), Lemma 3.1, §4 (large learning rates
  degrade OGD), §6 (Adam extension left open). [PP as fetched]
* Saha, Garg, Roy. *Gradient Projection Memory for Continual Learning.* ICLR 2021 (oral), arXiv 2103.09762. Read §4–7
  (layer-input bases by SVD with threshold, projection `g − gMMᵀ`, plain SGD, no biases, BN shared after task 1). [PR]
* Kirkpatrick et al. *Overcoming catastrophic forgetting in neural networks.* arXiv 1612.00796; DOI 10.1073/pnas.1611835114
  listed on the arXiv page (journal page not fetched; penalty formula not verified from the fetched page). [PR]
* Evron, Moroshko, Ward, Srebro, Soudry. *How catastrophic can catastrophic forgetting be in linear regression?* COLT 2022,
  arXiv 2205.09588 (abstract). [PR]
* Zhuang et al. *ACIL: Analytic Class-Incremental Learning with Absolute Memorization and Privacy Protection.* NeurIPS 2022,
  arXiv 2205.14922 (abstract: equivalence of incremental analytic learning to joint training). [PR]
* Liu, Fu, Du, Lee, Lin. *Continual Reinforcement Learning by Planning with Online World Models.* arXiv 2507.09177 (comments:
  ICML 2025 Spotlight). Abstract: FTL shallow online world model + MPC, immune to forgetting by construction, regret bound
  `O(√(K²D log T))`. [PR per comments]
* Barreto et al. *Successor Features for Transfer in Reinforcement Learning.* arXiv 1606.05312 (comments: NIPS 2017). [PR]
* Loshchilov, Hutter. *Decoupled Weight Decay Regularization.* ICLR 2019, arXiv 1711.05101. [PR]
* Ghashami, Liberty, Phillips, Woodruff. *Frequent Directions: Simple and Deterministic Matrix Sketching.* arXiv 1501.01711
  (2015; journal version not verified). Abstract bound `‖AᵀA − BᵀB‖₂ ≤ ‖A − A_k‖_F²/(ℓ−k)`. [PP as fetched]
* Code: PyTorch 2.14.1+cpu, `torch/optim/adam.py` lines 151, 419, 428 (read in `/workspace/venvs/clr`).
Classical results used with full proofs but **not re-sourced**: Taylor/constant-rank/identity theorems, Sherman–Morrison,
Fano's inequality, Cramér–Wold, invariance of domain, Rockafellar's subdifferential theorem, Kalman filter, block Cholesky,
recursive-summation error bound.

## 12. Index of results and status

Status codes: **P** = proved here; **N** = numerically checked (⟦script:id⟧ all PASS in `checks/RESULTS.md`);
**S** = known, cited from a fetched source; **C** = classical, proof included, not re-sourced; **E** = empirical only.

| # | one-line statement | status |
|---|---|---|
| 1.1 | `ΔL = gᵀΔ + ½ΔᵀHΔ + O(‖Δ‖³)` (exact integral form) | P, C, N(c01) |
| 1.2 | one SGD step: interference term + curvature term; at an old optimum forgetting is curvature-driven | P, N(c01) |
| 1.3 | at zero residual, 2nd-order loss forgetting = functional drift on old inputs (Gauss–Newton) | P, N(c01) |
| 1.4 | exact split of output change into routing + head + representation-drift terms | P, N(c02) |
| 1.5 | soft-gate expansion changes old outputs with all old params frozen; hard gate with certified margin is exact; routing discontinuity | P, N(c02) |
| 1.6 | stale momentum / weight decay move parameters with zero gradient (closed forms) | P, N(c02) |
| 1.7 | dead ReLU units are absorbing (plasticity loss) | P, N(c02) |
| 1.8 | forgetting with zero parameter change (endogenous data, value staleness, bootstrapping) | P, N(c04, c15) |
| 2.1 | linear-in-params: exact preservation iff update ⊥ old features; extends to span; covariance suffices | P, N(c03) |
| 2.3 | retention invariant R1–R5 ⇒ exact, +R6 ⇒ bitwise; each condition necessary by counterexample | P, N(c04) |
| 2.4 | fixed (stale) Jacobian null-space: leakage ≤ ½β‖D‖², tight | P, N(c05, c07) |
| 2.5 | re-linearised projection with stored inputs: error ≤ ½βηG·pathlength = O(η) | P, N(c05) |
| 2.6 | explicit 2-parameter example: first-order-exact updates erase the old output (1 → 0) | P, N(c05) |
| 2.7 | exact preservation on finite stored inputs = curved (P−r)-manifold | P, C |
| 2.8 | analytic nets: exact preservation on an open region ⇒ function unchanged everywhere | P, C; N(c06, monotonicity only — the result is not quantitatively robust) |
| 2.9 | ReLU/gated nets: certified-inactive units give exact (bitwise) regional preservation | P, N(c06) |
| 3.2 | free directions saturate: `r_T = min(d, Σn_t)` generically | P, N(c03) |
| 3.3 | zero-forgetting reachability ⇔ consistency; minimal expansion = rank of unexplained residual | P, N(c03); (a) also S (ICL) |
| 3.4 | layer-wise (GPM, complete bases, final displacement) projection is exact on stored inputs; ⊆ null(J) | P, N(c07); idea S (GPM) |
| 3.5 | price of exactness: GPM free dims < OGD free dims; layer 1 saturates after `d_0+1` inputs | P, N(c07) |
| 4.1 | ridge: `(A,B,c)` sufficient; incremental = joint; RLS exact | P, C, N(c08) |
| 4.2–4.3 | exponential families; Bayes linear-Gaussian = ridge = static Kalman filter | P, C, N(c09) |
| 4.4 | reproducing joint optima for all quadratic futures ⇒ must retain past loss up to a constant | P |
| 4.5 | logistic loss determined by unsigned multiset + sum; no continuous statistic of dim `< nd` | P, N(c09) |
| 4.6–4.7 | fp error: `κ(A)(N + c_d)u`; Cholesky/QR ≈ κu; naive RLS governed by `1/λ`; Kahan fixes `N`-growth | P, C, N(c08), E |
| 4.8 | unlearning by subtraction/downdate: error amplified by `‖A_before‖/‖A_after‖`; refactor from retained data avoids it | P, N(c16), E |
| 5.1 | b bits of persistent state: `E[#recalled] ≤ (b+N)/κ` (Fano curve sharper) | P, C, N(c10) |
| 5.2 | fixed `d` features: residual `k(n−d)σ²`; forced old change ≥ ‖r‖/‖c‖ (attained) | P, N(c11) |
| 5.3 | width-1 ReLU: two tasks, SSE ≥ ½ on the union for every parameter; width 2 fits | P, N(c11) |
| 5.4 | `P`-param locally Lipschitz model cannot interpolate `nk > P` generic targets | P, N(c11) |
| 5.6 | contradiction: retention of predictions costs `(y₁−y₀)²`; EW-RLS exact; `MSE(ρ)` formula; `ρ* < 1` iff drift; `ρ* = 1 − K_ss` | P, N(c12) |
| 5.7 | discount the data, not the prior (wind-up) | P, N(c08) |
| 5.8 | certifying failure prob. `p` needs `≈ ln(1/δ)/p` failure-free trials (12 nines ≈ 3·10¹²) | P, N(c10) |
| 6.1 | gradient projection survives preconditioner `D` iff `DΠ = ΠD`; diagonal `D`: iff mask | P, N(c13) (Kronecker part: P only) |
| 6.2 | stale momentum leakage `−ημ/(1−μ)UUᵀm` | P, N(c13) |
| 6.3 | coupled L2 and decoupled decay leak | P, N(c13), CODE |
| 6.4 | project the final displacement: invariant for any optimizer; `−ΠDΠg` is descent | P, N(c13, c07) |
| 6.5 | masks + Adam: zeroed grads still move with stale moments; `grad=None` freezes | P, N(c13), CODE |
| 7.1 | zero-padding counterexample (old prediction 2 → 3) | P, N(c14) |
| 7.2 | zero-padding = joint on counterfactual history; exact iff new features vanish on history (sufficient), fails when not in old span (necessary-type); linear-in-old ⇒ exact from stats | P, N(c14) |
| 7.3 | unrestricted future features ⇒ exactness needs the archive (multiset of inputs) | P |
| 7.4 | archive backfill + block Cholesky = joint; cost `O(d_1²d_2 + d_1d_2² + d_2³)` | P, C, N(c14) |
| 7.5 | pre-declared reservoir gives exact expansion without archive, `O(D²)` | P, N(c14) |
| 7.6 | stagewise residual heads: gap `tr(δ1ᵀS11δ1)`; joint iff `A12W2* = 0` | P, N(c14) |
| 7.7 | subsampled archive `O(m^{-1/2})`; FD-sketch bound; migration semantics | P, S (FD), N(c14) partly |
| 8.1 | world-model objective task-invariant (ICL assumption holds); exact statistics; values conflict | P, N(c15) |
| 8.2 | misspecification ⇒ dilution; local features ⇒ none | P, N(c15) |
| 8.3 | bootstrapping propagation ≤ `γp/(1−γ+γp)` | P, N(c15) |
| 8.4 | linear TD fixed point `D`-invariant iff realisable (sufficient), else `D`-dependent | P, N(c15) |
