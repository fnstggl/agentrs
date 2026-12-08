# Extending the Ideal Continual Learner: rigorous answers to Part 4's ten questions

Author: ICL-MATH (CLR lab), 2026-12-08. Builds on `ICL_PAPER_NOTES.md` (paper results, errata). Numerical evidence is
in `checks/` and `checks/RESULTS.md`. Python: `/workspace/venvs/clr/bin/python`, CPU, 2 threads.

Tags: `[THM-src]` stated in Peng, Giampouras & Vidal (ICML 2023); `[THM-ours]` proved here (proof in this file);
`[EMP-ours Cxx]` numerical check; `[HYP]` conjecture or unproved; `[PR]/[PP]` cited sources (abstract-level only,
see `ICL_PAPER_NOTES.md` §11).

**Status words.** *proved*: a complete proof is in this file. *counterexample*: an explicit construction refutes the
claim. *sketch*: the argument is given but some standard step is cited, not proved. *open*: not settled.

---------------------------------------------------------------------------------------------------------------------

## 0. Summary of results

| id | one-line statement | status | evidence |
|---|---|---|---|
| E1 | Layer-wise input-null-space **displacements** preserve every activation and output on the protected samples exactly, for any step size and optimiser, in any per-sample architecture built from linear maps and fixed maps (biases, residuals, LayerNorm, attention, recurrence, tying, routing included) | proved | C03 A1, A3, B1, C1 |
| E1.a | Projecting *gradients* is not enough: Adam, AdamW weight decay and stale momentum leak | proved + counterexample | C03 A4-A6 |
| E1.b | Element-wise parameters (norm gains, per-channel scales) freeze after ≤ 2 protected samples | proved | C03 A1 (LN) |
| E1.c | BatchNorm in train mode, and soft-gating or softmax-output growth, are not exactly protectable (exact only in the limit of logit → −∞) | counterexample | C03 A8, D1 |
| E2 | Off the protected set nothing is guaranteed. Exact closure = inputs whose activations stay in the protected spans at every layer (the affine hull for affine nets; fails even for convex combinations after a ReLU). Bound: Δf(x) ≤ Σ_ℓ (Lipschitz × weight norms) × ‖ΔW_ℓ‖ × span residual r_ℓ(x) | proved + counterexample | C03 A7, C01h |
| E3 | Layer-wise protection is a sound but **incomplete** inner approximation of the ICL set K for depth ≥ 2. It can lose all plasticity although a shared solution exists. Function-level (Jacobian) protection is only first-order | proved + counterexample | C03 G1, H1, H2 |
| E4 | ReLU-aware **polyhedral** protection (equalities on active samples, inequalities on inactive ones) is exact for finite steps and has per-unit DOF d+1−rank(active rows). Sparse activations with probability p multiply exact capacity by about 1/p. A scalar "margin budget" per unit makes it cheap | proved | C03 F1, F2 |
| E5 | Exact in exact arithmetic, not bit-exact in floating point: round-off is amplified by the updated downstream weight norms. Bit-exactness requires structural isolation (protected computation untouched) | proved (bound) | C03 A1, E1, E2 |
| Q2.1 | With noise that has a density, ∩_t G_t ≠ ∅ a.s. **iff** rank([X_1;…;X_T]) = Σ_t rank X_t (row spaces in direct sum); otherwise empty a.s. | proved | C04a |
| Q2.2 | Literal ICL† is statistically **inconsistent** under recurrence: error stays σ²tr((XᵀX)⁻¹), whereas pooling gives /T | proved | C04b |
| Q2.3 | Per-task χ² slabs {w: L_i(w) − c_i ≤ σ²χ²_{r_i,1−δ/T}} contain w* w.p. ≥ 1−δ. Every member satisfies ‖X_i(w−w*)‖ ≤ 2√s_i. Storage grows with T | proved | C04c |
| Q2.4 | The O(n²) RLS confidence ellipsoid contains w* w.p. 1−δ (fixed design), gives a per-task bound ‖X_i(w−w*)‖² ≤ 4β, and converges to the ICL† set as σ → 0. Ridge with λ → 0 gives the min-norm ICL point | proved | C04d |
| Q2.5 | Rank truncation at τ: ‖X_i(w_T − w_i)‖ ≤ τ‖w_T − w_i‖ for every old task | proved | C04e |
| Q2.6 | The CLR null-space update is exactly the CMF subspace-sum update on the rows (primal and dual are the same computation) | proved | C01d |
| Q3.1 | Fixed features ⇒ exact matrix-CLR. In an RKHS with a strictly positive-definite kernel, exact ICL **is** storing every distinct input (storage ∝ #samples) | proved | — |
| Q3.2 | Given layer targets, each layer's protected update is a constrained least-squares problem, solvable iff the targets agree with the old map on new activations inside the protected span; minimal solution ΔW = R A_⊥⁺ | proved | C09c |
| Q3.3 | Entanglement obstruction: an input whose activations lie in the protected spans at every layer has a frozen output | proved | C09c |
| Q3.4 | Exact local plasticity: a compact-support gadget (2d+1 ReLUs) silent on all protected representations can give any new input any output exactly. A half-space ReLU can do it iff the new representation lies outside the protected convex hull | proved | C09b |
| Q4.1 | Noise-free rank-driven expansion grows by dim S_t − dim(S_t ∩ Σ_{<t} S_i). Total = dim Σ S_i = intrinsic **linear** rank of the mechanism dictionary, independent of #experiences and order | proved | C02b-d |
| Q4.2 | Thresholded expansion under noise ‖E‖ ≤ η: no spurious growth iff τ > η + ‖Y_∥‖·ρ (ρ = leakage of the frozen basis); nothing missed iff the novel singular values exceed τ + η + ‖Y_∥‖ρ | proved | C02e |
| Q4.3 | Counterexamples: exact-rank growth under noise → n; drift along a curve → n; a 1-dimensional manifold in Fourier features → 2K | counterexample | C02e-g |
| Q4.4 | Lower bound: N incompressible b-bit facts need ≥ Nb bits of state, so growth must be ≥ linear in novel *information* | proved | — |
| Q5.1 | Upper-layer ICL sets stay valid iff the protected lower-layer activations are unchanged, or change by a known invertible linear map | proved | C06c |
| Q5.2 | No finite statistic of old features suffices for arbitrary future features: the minimal sufficient statistic is the empirical distribution (the data) | proved + counterexample | C06a |
| Q5.3 | Zero-padding old statistics for new features equals joint training iff the new features are zero on all old data | proved | C06b |
| Q5.4 | Known invertible linear re-parametrisation migrates statistics exactly. Ridge is not invariant under non-orthogonal maps | proved | C06c |
| Q6.1 | Exact storage of a k-dimensional affine solution set needs ≥ (n−k)(k+1) reals (≥ that × log(1/ε) bits). Quadratic is unavoidable for generic mid-rank protected subspaces | proved (bits: sketch) | — |
| Q6.2 | Sub-quadratic exact storage exists iff protected subspaces are low or co-low rank, or aligned with block, sparse or coordinate structure (routing, slot addressing, layer factorisation) | proved | C03 C1, E2 |
| Q7.1 | Conflict statistic Δ = RSS_pool − RSS_old − RSS_new is computable from (A, b) alone. Under H0, Δ/σ² ~ χ²_q with q = dim(row X_old ∩ row X_new); under H1, non-central χ² | proved | C05a,c,d |
| Q7.2 | Forgetting budget = test threshold: Δ = ‖X_o(w_p − ŵ_o)‖² + ‖X_n(w_p − ŵ_n)‖², so pooling at Δ ≤ τ moves old fitted outputs by ≤ √τ | proved | C05b |
| Q7.3 | If old and new tasks share the input distribution but differ in the output, no context-free predictor can avoid an excess risk π_oπ_n E(μ_o − μ_n)² | proved | — |
| Q7.4 | Observed context restores the shared-model assumption exactly in the context-interaction feature space | proved | C07c |
| Q8.1 | Stationary realizable dynamics (or a POMDP predictive model) under strictly proper losses satisfy Assumption 2 for **any** visitation sequence. K*_t = models agreeing on the union of visited supports; the ICL null space = the epistemically unidentified directions | proved | C07b |
| Q8.2 | Task-agnostic values and policies under different rewards violate Assumption 2. A misspecified world model under changing visitation also can | proved | C07c |
| Q8.3 | ICL over bootstrapped (fitted-value-iteration) targets freezes the first wrong target | counterexample | C07a |
| Q9.1 | "Old data were wrong" and "the world changed" are indistinguishable from data alone (sum of error probabilities = 1). Re-probing decides what to predict now; provenance is needed to decide what to archive | proved | — |
| Q9.2 | Protect evidence (sufficient statistics), not estimates: pooling is the BLUE (best linear unbiased estimator); freezing estimates is inconsistent | proved (Gauss-Markov cited as standard) | C04b |
| Q9.3 | A merged subspace cannot be down-dated; segment-level (A_j, b_j) can | proved | — |
| Q9.4 | Bounded drift: slabs inflated by ρ_i(t) keep the current truth feasible (predictor-corrector with inflation) | proved | — |
| Q10.1 | Under Assumption 1, exact ICL never loses plasticity for compatible tasks, even when K_t is a single point. "Saturation" is an Assumption-1 failure (capacity or conflict) | proved | C09d |
| Q10.2 | DOF accounting: CLR n − rank; layer-wise Σ_ℓ d_out,ℓ(d_in,ℓ + 1 − r_ℓ); polyhedral per unit; per-expert | proved | C03 B1-B2, C1, F1-F2 |
| Q10.3 | Expansion is unavoidable once N·d_out generic protected constraints exceed the model's p parameters (Sard), or when facts are incompressible (Q4.4) | proved | — |
| Q10.4 | Exact plasticity renewal: units dormant on the protected set are free. Any unit whose protected activation column lies in the span of the others can be exactly freed and re-initialised: H − rank(A(P)) units per layer | proved | C09a, C03 G1 |

The ten questions and where they are answered: Q1 §1, Q2 §2, Q3 §3, Q4 §4, Q5 §5, Q6 §6, Q7 §7, Q8 §8, Q9 §9,
Q10 §10. Part-3 questions 2, 7 and 10 are mapped in §11. Implications for CAM are in §12; measurements in §13.

---------------------------------------------------------------------------------------------------------------------

## 1. Q1 — Deep architectures whose learning operations satisfy ICL exactly

### 1.1 Definitions

* **Per-sample computation graph.** A network is a finite directed acyclic graph. Each node computes either
  * a *parametric linear node*: v = W a, where a is the concatenation of the node's parents plus a constant 1 if it has
    a bias, and W is trainable; or
  * a *fixed node*: any map with no trainable parameters (or frozen ones). Examples: activations, residual additions,
    concatenation, per-sample normalisation, attention scores, softmax and mixing, top-k selection.
* "Per-sample": for an input x (which may be a whole sequence), every node value depends only on x.
* A matrix W may be **used** at several nodes (weight tying, recurrence over time, convolution over positions,
  attention over positions); U(W) denotes its uses.
* **Protected set** P = {x_1, …, x_N}: the inputs whose behaviour must be retained, e.g. all training inputs of
  protected tasks.
* At parameters θ⁰, define for each trainable W the protected input matrix
  A_W(θ⁰) = [a_u(x_i; θ⁰)] over u ∈ U(W), i ≤ N, with each input as a column, and S_W := range(A_W(θ⁰)).
* **Exact retention invariant (ERI).** f(x_i; θ) = f(x_i; θ⁰) for all x_i ∈ P. The *strong* ERI additionally asks
  that every intermediate node value on P is unchanged.
* **ICL-soundness.** A learning operator is ICL-sound w.r.t. P if every update preserves ERI. Under Assumption 1, with
  P = all data of the solved tasks, this keeps θ inside K_{t-1}.
* **ICL-completeness.** The operator can reach every point of K_{t-1} (the full constraint set of Definition 1).

### 1.2 Theorem E1 (layer-wise displacement null space ⇒ exact retention) [THM-ours; 3-layer case stated in the paper's App. D.1, see THM-src]

*Statement.* Let θ differ from θ⁰ only in trainable matrices, with displacements ΔW = W − W⁰ satisfying ΔW·S_W = 0 for
every trainable W. Then:
* (i) every node value on every protected input is identical under θ and θ⁰ (strong ERI);
* (ii) Θ_P(θ⁰) := {θ : ΔW S_W = 0 ∀ W} is an affine subspace, and A_W(θ) = A_W(θ⁰) for every θ ∈ Θ_P(θ⁰). So the
  projectors P_W^⊥ = I − Q_W Q_Wᵀ (Q_W an orthonormal basis of S_W), computed **once**, remain valid for every later
  update, of any size, with any update rule, as long as each update is applied as ΔW ← ΔW·P_W^⊥.

*Proof.* Order the nodes topologically and induct.
* Input nodes are equal under θ and θ⁰.
* A fixed node is a fixed function of equal parent values on each protected sample.
* For a linear node u that uses W, the induction hypothesis gives a_u(x_i; θ) = a_u(x_i; θ⁰) ∈ S_W. Hence
  W a_u(x_i; θ) = W⁰ a_u(x_i; θ⁰) + ΔW a_u(x_i; θ⁰) = W⁰ a_u(x_i; θ⁰).
* For (ii): the constraint is linear in ΔW, so the set is affine. A_W(θ) is assembled from node values on P, which (i)
  shows are unchanged. Composing updates that each satisfy the constraint keeps the total displacement in the same
  linear space. ∎

[EMP-ours C03 A1: MLP with biases, residual block and LayerNorm, random projected displacement at scale 1: relative
change 8.5e-14 (unprojected scale 1e-3: 6e-3).]
[EMP-ours C03 A3: 400 projected GD steps reduce the new-task loss from 1.96 to 0.001, with protected change 4e-15.]
[EMP-ours C03 B1: two self-attention blocks, 3 protected sequences × 6 tokens: 8.2e-14.]
[EMP-ours C03 C1: top-1 MoE with a projected router and per-expert projectors: routing identical, change 2.3e-13.]

### 1.3 Corollaries (scope of E1) [THM-ours]

* **E1.a — optimiser-agnostic only through displacements.** E1 constrains the *final displacement*. Projecting
  gradients and then applying a non-linear optimiser transformation is not sufficient:
  * Adam: m ⊘ (√v + ε) leaves S_W^⊥ because of the element-wise division.
  * Decoupled weight decay −λW moves W along itself.
  * A momentum buffer accumulated under an earlier, larger allowed space keeps components the new projector forbids.

  Fix: project the total step (including decay and momentum) with the *current* projector.
  [C03 A4-A6: projected-gradient Adam, AdamW and stale momentum change protected outputs by 6.3e-1, 6.3e-1 and
  1.4e-2; displacement projection gives 3e-15, 3e-15 and 1e-15.]
* **E1.b — biases and element-wise parameters.**
  * Biases are linear maps of the constant input 1, so the projector must act on the augmented input [a; 1].
    [C03 A2: updating biases outside the projector changes protected outputs by 4.0 (relative).]
  * An element-wise gain/shift (γ_k z_k + β_k) is a linear map with input (z_k, 1). Exact protection forces
    (Δγ_k, Δβ_k) ⊥ (z_k(x_i), 1) for all i. After two protected samples with distinct z_k(x_i), the coordinate is
    frozen. LayerNorm/RMSNorm gains, per-channel scales, PReLU slopes and learned temperatures therefore freeze almost
    immediately.
* **E1.c — normalisation and stochastic layers.**
  * Per-sample normalisation (LayerNorm, RMSNorm) is a fixed node and is fine.
  * BatchNorm in training mode is not per-sample: a protected sample's output depends on its batch partners even
    with zero parameter change [C03 A8: difference 2.0].
  * BatchNorm running statistics are parameters updated outside any projector, so they must be frozen.
  * Dropout is harmless only if retention is defined in eval mode.
* **E1.d — attention and sequences.**
  * Every position of every protected sequence is a column of S_W for W_Q, W_K, W_V and the attention-output map.
  * Attention mixing is a fixed node, so it is preserved because q, k, v are.
  * Capacity cost: N·L columns. A d-dimensional map saturates after about (d+1)/L sequences.
    [C03 B1-B2: 18 protected tokens leave DOF 25−18 = 7; 30 tokens leave 0.]
* **E1.e — recurrence, tying, convolution.** S_W is the span over *all uses*: all time steps, all tied positions, all
  convolution patches (im2col columns) of all protected inputs. The induction is the unrolled graph.
* **E1.f — embeddings and slot memories.**
  * One-hot (or sparse-address) inputs make S_W a coordinate subspace. Exact protection then means: never update
    rows/slots addressed by P.
  * This is bit-exact, because protected computation touches no changed parameter.
    [C03 E2: float32 table, 1000 updates to unaddressed rows: change exactly 0.]
* **E1.g — hard routing (top-k, MoE, product keys).**
  * Top-k is a fixed node of the router logits, so a protected router plus per-expert projectors (built only from the
    tokens routed to each expert) is exact.
  * *Adding* experts or keys adds logits. Exactness then requires the **margin condition**: for every protected input,
    every new logit stays strictly below the k-th selected logit.
    [C03 C2: a new expert below the margin re-routes 0 protected tokens; a key aligned with a protected token
    re-routes 20.]
* **E1.h — soft gating and growing softmax outputs are not exactly protectable.**
  * Adding an output or expert with logit z_new rescales old probabilities by 1/(1 + Σ e^{z_new − LSE}).
  * Exactness holds only in the limit z_new → −∞. The argmax is preserved iff z_new < max old logit.
    [C03 D1: max change 3.6e-2 at bias 0, 1.7e-6 at −10, 3.6e-15 at −30.]

### 1.4 Theorem E2 (what E1 does not preserve) [THM-ours]

*(a) Exact closure set.* Let C(θ⁰) = {x : a_u(x; θ⁰) ∈ S_W for every use u of every trainable W}. Then
f(x; θ) = f(x; θ⁰) for all x ∈ C(θ⁰) and θ ∈ Θ_P(θ⁰). (Same induction as E1.)
* For affine networks (all fixed nodes affine), C(θ⁰) contains the affine hull of P.
* With biases, the closure is affine, not linear: a linear combination Σ c_i x_i is covered only if Σ c_i = 1.
* After a ReLU, C(θ⁰) need not contain even the convex hull of P.
* [C03 A7: affine net, affine combinations change by 4e-11 while non-affine ones change by 7e4. ReLU+LN net: change
  5.2 at convex combinations, 10.0 at the midpoint of two protected inputs.]

*(b) Quantitative bound off P.* Take a chain network h_ℓ = φ_ℓ(W_ℓ ĥ_{ℓ−1}), with φ_ℓ L_ℓ-Lipschitz and
ĥ = [h; 1]. Let r_ℓ(x) := dist(ĥ_{ℓ−1}(x; θ⁰), S_{W_ℓ}) be the *span residual* of x at layer ℓ, and
e_ℓ(x) := ‖h_ℓ(x; θ) − h_ℓ(x; θ⁰)‖. Then

    e_ℓ ≤ L_ℓ (‖W_ℓ‖ e_{ℓ−1} + ‖ΔW_ℓ‖ r_ℓ(x)),   so   e_L ≤ Σ_ℓ (Π_{j=ℓ}^{L} L_j)(Π_{j=ℓ+1}^{L} ‖W_j‖) ‖ΔW_ℓ‖ r_ℓ(x),

with W_ℓ the updated weights and ‖·‖ the spectral norm. (Strictly, e_{ℓ−1} should be the change of the augmented
vector ĥ; the constant coordinate does not change.)

*Proof.* Decompose W_ℓ ĥ_{ℓ−1}(x; θ) − W⁰_ℓ ĥ_{ℓ−1}(x; θ⁰) = W_ℓ(ĥ(x; θ) − ĥ(x; θ⁰)) + ΔW_ℓ ĥ(x; θ⁰). Since
ΔW_ℓ P_S = 0, the last term equals ΔW_ℓ (I − P_S) ĥ(x; θ⁰), whose norm is ≤ ‖ΔW_ℓ‖ r_ℓ(x). Apply the Lipschitz
property and unroll. ∎

So forgetting on held-out inputs of old tasks is controlled by three measurable quantities:
* how well protected activations span held-out activations (r_ℓ);
* the displacement size;
* weight norms.

*(c) Population risk.* Even for one linear layer under exact ICL† with the min-norm rule, an old task's population
error is not monotone in t (`ICL_PAPER_NOTES` §5.6). [C01h: increases at some step in 192 of 200 random streams.]

### 1.5 Theorem E3 (layer-wise protection is sound but incomplete) [THM-ours]

* *(a) Soundness.* If θ⁰ ∈ K_{t−1} and P contains all data of tasks < t, then Θ_P(θ⁰) ⊂ K_{t−1}: protected losses
  depend only on protected outputs.
* *(b) Completeness at depth 1.* For a single linear layer (CLR), Θ_P(θ⁰) = K_{t−1}: Θ_P is ŵ + ∩ null(X_i).
* *(c) Incompleteness at depth ≥ 2 (counterexample).*
  * Network: f(x) = v₁ relu(w₁x) + v₂ relu(w₂x), with θ⁰ = (w = (1,1), v = (½,½)).
  * Protected: f(1) = 1. New task: f(−1) = 1.
  * Layer-wise protection forces Δw = 0 (the input 1 spans ℝ¹) and Δv ∈ span(1, −1), so f(−1) ≡ 0 on Θ_P. The best
    reachable error is 1.
  * Yet θ* = (w = (1, −1), v = (1, 1)) ∈ K_1 solves both. It is reachable by an **exact path that leaves Θ_P(θ⁰)**:
    1. set v = (1, 0) (allowed: Δv ⊥ the protected hidden activations (1, 1));
    2. move w₂ to −1 (unit 2 now has zero outgoing weight, so f is unchanged everywhere);
    3. set v₂ = 1 (unit 2 is now inactive on the protected input).

    Every waypoint keeps f(1) = 1. [C03 G1.]
  * The path needs the protected activations to be *recomputed* after step 2, i.e. it needs the protected inputs or
    their stored layer activations. Exploring more of K than the inner approximation costs data-like storage.
* *(d) Function-level (Jacobian null-space / OGD-style) protection is first order only.*
  * For f = a·b·x and a step η along the Jacobian-null direction (a, −b)/‖·‖, |Δf| = η²ab/(a²+b²) ≠ 0.
    [C03 H1: slope 2.00.]
  * For an MLP the measured slope is 2.47 and |Δf| = 5.8e-3 at η = 0.1. [C03 H2.]
  * The set {θ : f(P; θ) = const} is a curved manifold, so straight-line steps leave it. Exactness at finite step size
    needs the constraint to be *affine in the updated parameters*, which is what layer-wise (or polyhedral) protection
    provides.

### 1.6 Theorem E4 (ReLU-aware polyhedral protection) [THM-ours; novelty not checked against the literature]

*Setting.* Layer h = relu(W ĥ) with fixed (protected) inputs ĥ_i. Write z_{ki} = w_kᵀ ĥ_i and
A_k = {i : z_{ki} > 0} (the protected samples on which unit k is active). Then relu(z_{ki} + Δz_{ki}) = relu(z_{ki})
iff either (z_{ki} > 0 and Δz_{ki} = 0) or (z_{ki} ≤ 0 and z_{ki} + Δz_{ki} ≤ 0). Hence the exact allowed set for unit
k is the convex polyhedron

    𝒫_k = {Δ : Δᵀ ĥ_i = 0 ∀ i ∈ A_k;  Δᵀ ĥ_i ≤ −z_{ki} ∀ i ∉ A_k}  ⊇  null-space set {Δ : Δᵀ ĥ_i = 0 ∀ i}.

*Claims.*
* (i) Every Δ_k ∈ 𝒫_k (finite, not infinitesimal) preserves the layer's outputs on P exactly. Combined layer by layer
  with E1's induction, the network's protected outputs are preserved exactly.
* (ii) If all inactive samples have a strict margin (z_{ki} < 0), the affine hull of 𝒫_k has dimension
  d + 1 − rank(ĥ_{A_k}), versus d + 1 − rank(ĥ_P) for the null space.
* (iii) If each unit is active on a fraction p of protected samples (generic inputs), a unit saturates after about
  (d+1)/p protected samples instead of d+1.
* (iv) *Margin-budget variant.* Let N_k be the null space of the active rows and m_k := min_{i∉A_k} (−z_{ki}) / ‖P_{N_k} ĥ_i‖.
  Any sequence of displacements in N_k whose *cumulative* norm stays below m_k keeps every inactive sample inactive.
  Storage: an orthonormal basis of the active span plus one scalar per unit.

*Proof.*
* (i): by the case analysis above, since the inputs ĥ_i are unchanged (induction).
* (ii): with strict margins, 0 lies in the interior of the inequality constraints, so near 0 the polyhedron coincides
  with the equality subspace.
* (iii): rank(ĥ_{A_k}) ≈ min(p N, d + 1) for generic inputs.
* (iv): Δᵀ ĥ_i = Δᵀ P_{N_k} ĥ_i ≤ ‖Δ‖ ‖P_{N_k} ĥ_i‖ < −z_{ki}. The triangle inequality handles cumulative sums. ∎

[C03 F1: N = 30 > d+1 = 21. Null-space DOF per unit is 0; polyhedral DOF is 5.8 at p = 0.5 and 18.3 at p = 0.1. After
a polyhedral step the hidden activations change by 1.5e-14 and 2.7e-15.]
[C03 F2: samples to saturation 50, 110 and 250 for p = 0.5, 0.25, 0.1; prediction (d+1)/p = 42, 84, 210.]

*Costs.*
* Exact polyhedral protection needs the individual inactive constraints, i.e. the protected activations: O(N d) per
  layer, data-like.
* The margin-budget variant needs per-unit active subspaces: Σ_k d·rank(ĥ_{A_k}). This exceeds the layer-wise d² when
  units are many and dense.
* Activations with flat regions (ReLU zero region, hard thresholds, k-winners-take-all, top-k routing) admit such
  inequality freedom. Strictly monotone activations (tanh, sigmoid) admit none. GELU/SiLU admit only isolated
  coincidences.

**Exact capacity prefers sparse, piecewise-constant gating.**

### 1.7 Theorem E5 (floating point) [THM-ours]

*Statement.* With round-off unit ε:
* A computed projected displacement satisfies ‖ΔW_fl a_i‖ ≤ c ε ‖ΔW‖ ‖a_i‖ per update. Over k updates this accumulates
  linearly in the worst case, and like √k for random rounding.
* The forward pass on P then amplifies layer-ℓ round-off by about Π_{j>ℓ} ‖W_j‖ with the *updated* weights.
* Bit-exact retention holds iff the protected forward computation is literally unchanged: same parameters on the
  protected path, same operation order, deterministic kernels.

[C03 A1: protected relative change 8.5e-14, 7.7e-11, 8.2e-8, 8.0e-5 for displacement scales 1, 10, 100, 1000.]
[C03 E1: float32 drift 2.6e-7, 4.2e-7, 3.1e-6 after 10, 100, 1000 updates; float64 4.8e-16 to 4.5e-15.]
[C03 E2: disjoint slots give exactly 0.]

For "12-nines" retention claims (directive Part 3), null-space protection must specify a numerical tolerance, while
structural isolation can claim bit-exactness.

### 1.8 Answer to Q1

**Yes, for a broad class and with precise limits.**
* Every per-sample architecture composed of linear maps and fixed maps admits learning operations that satisfy
  ICL-soundness exactly relative to a protected sample set: layer-wise (E1) or ReLU-polyhedral (E4) constraints on
  the final displacement. This holds for any step size and any optimiser, if the displacement is projected.
* Required hygiene: biases inside the projector; element-wise parameters frozen; BatchNorm and stochastic layers
  removed or frozen; routing margins enforced; class or expert growth handled by explicit −∞ (or bounded) logits.
* *What exactness does not mean:*
  * (a) Not ICL-completeness at depth ≥ 2 (E3): plasticity is lost faster than the true K shrinks.
  * (b) Nothing off the protected set (E2): generalisation is not protected. Measure span residuals r_ℓ and held-out
    old-task errors.
  * (c) Not bit-exactness (E5).
* The capacity cost is the rank of protected activations per layer: it saturates after about fan-in samples, times
  1/p with sparse activations (E4), and per expert with routing (E1.g).

### 1.9 What to measure (Q1)

* Per layer: r_ℓ = rank of protected activations, remaining DOF d_ℓ + 1 − r_ℓ, polyhedral DOF.
* Span residuals r_ℓ(x) on held-out old-task inputs.
* Protected output drift in float32 and float64 versus number of updates.
* Fraction of the new-task loss reduction achievable inside Θ_P versus unconstrained (the intransigence ratio).
* Routing margins and the number of re-routed protected tokens after each expansion.
* The ratio ‖projected step‖ / ‖raw step‖ for every optimiser state.

---------------------------------------------------------------------------------------------------------------------

## 2. Q2 — Representing the set of valid historical weights without storing data

### 2.1 Exact (noise-free) affine case

For losses with affine solution sets (squared loss over linear-in-parameter models), K_t = ŵ_t + range(N_t). The
representations:

| representation | content | storage (reals) | updates | down-dates |
|---|---|---|---|---|
| primal (paper, Prop. 5) | ŵ_t, N_t = ONB of ∩ null(X_i) | n(1 + k_t) | per task, O(m k² + n k k′) | no |
| dual (rows) | ŵ_t, Q_t = ONB of Σ row(X_i) | n(1 + r_t) | same | no |
| primal or dual, switching at r = n/2 | as above | n(1 + min(r_t, n − r_t)) | same | no |
| sufficient statistics (RLS) | A_t = Σ X_iᵀX_i, b_t = Σ X_iᵀy_i | n(n+1)/2 + n | rank-m update | yes (subtract a segment) |
| minimum (affine Grassmannian) | coordinates on AG(k, n) | (n − k)(k + 1) = r(n − r + 1) | — | — |

[C01 storage line, n = 60, r = 40: primal 1260, dual 2460, covariance 1890, minimum 840.]

**Theorem Q2.6 (CLR = CMF on rows)** [THM-ours]. range(N_t)^⊥ = Σ_{i≤t} row(X_i). So the dual update
Q_t = orth([Q_{t−1}, (I − Q Qᵀ)X_tᵀ]) is the paper's §3.2.2 continual-matrix-factorisation update applied to
Y_t = X_tᵀ. Both forms produce the same particular solution: the minimum-norm correction inside range(N_{t−1}).
[C01d: agreement 2e-15.]

### 2.2 Deep (layer-wise) case

E1 needs, per trainable matrix, the protected input subspace S_W. Total storage is Σ_W d_W·min(r_W, d_W − r_W),
independent of N and T. No data is stored. The price is incompleteness (E3) and saturation (§10).

### 2.3 Noise: exact sets are generically empty

**Theorem Q2.1 (generic emptiness)** [THM-ours; C04a].
* *Model.* y_t = X_t w* + ε_t, where the stacked noise has a density on ℝ^{Σ m_t}.
* *Claim.* ∩_t G_t ≠ ∅ almost surely iff rank(X) = Σ_t rank(X_t), with X the stacked design. Otherwise it is empty
  almost surely.
* *Proof.*
  * G_t = {w : X_t w = P_t y_t}, where P_t projects onto range X_t (normal equations ⇔ X_t w = P_t y_t).
  * So the intersection is non-empty iff ∃ v with X_t v = P_t ε_t for all t, i.e. iff e := (P_t ε_t)_t ∈ range(X).
    Here X is viewed as a map ℝⁿ → V := ⊕_t range(X_t), and dim V = Σ r_t.
  * e has a density on V: an orthogonal projection of an absolutely continuous vector is absolutely continuous on the
    image.
  * If rank X < Σ r_t, range(X) is a proper subspace of V, hence Lebesgue-null, so P(e ∈ range X) = 0.
  * If rank X = Σ r_t, then range(X) = V. ∎
* *Corollaries.*
  * Any recurrence of an input direction kills Assumption 1. [C04a: "X₂ = X₁": 0/200 trials non-empty.]
  * So do generic tasks with Σ r_t > n. [C04a: "6+6 > 10": 0/200.]
  * Row spaces in direct sum keep it. [C04a: "3+4": 200/200.]

**Theorem Q2.2 (inconsistency of literal ICL† under recurrence)** [THM-ours; C04b].
* *Claim.* If task t repeats the same full-column-rank design X with fresh noise of variance σ², ICL† returns
  ŵ_T = ŵ_1 for all T. So E‖ŵ_T − w*‖² = σ² tr((XᵀX)⁻¹) does not decrease. Pooled least squares achieves
  σ² tr((XᵀX)⁻¹)/T.
* *Proof.* K_1 = {ŵ_1}, so every later step minimises over a single point. ∎
* More generally, ICL† estimates each direction from the **first** task that observes it: a "first-come" estimator.
* [C04b: 0.325 / 0.352 / 0.357 / 0.329 for T = 1, 4, 16, 64 versus pooled 0.325 / 0.088 / 0.021 / 0.0054.]

### 2.4 The right relaxations and their guarantees

**Theorem Q2.3 (per-task χ² slabs)** [THM-ours; C04c].
* *Model.* y_i = X_i w* + ε_i with ε_i ~ N(0, σ²I) independent, and r_i = rank X_i.
* *Construction.*
  * s_i := σ² χ²_{r_i}(1 − δ/T). For an unbounded stream use δ_i = 6δ/(π² i²).
  * 𝒮_T := ∩_{i≤T} {w : L_i(w) − c_i ≤ s_i} = ∩_i {w : ‖X_i(w − ŵ_i)‖² ≤ s_i}, where ŵ_i is task i's least-squares
    solution.
* *Claims.*
  * (i) w* ∈ 𝒮_T for all T simultaneously w.p. ≥ 1 − δ.
  * (ii) On that event, every w ∈ 𝒮_T satisfies ‖X_i(w − w*)‖ ≤ 2√s_i for every i (bounded in-sample forgetting
    relative to the truth).
  * (iii) 𝒮_T is nested and decreasing.
  * (iv) Storage is ŵ_i plus an n × r_i factor of X_iᵀX_i per task, which grows linearly in T.
* *Proof.*
  * L_i(w) − c_i = ‖X_i(w − ŵ_i)‖² (Pythagoras).
  * L_i(w*) − c_i = ‖P_{X_i} ε_i‖² ~ σ² χ²_{r_i} (Cochran). A union bound gives (i).
  * (ii): the triangle inequality ‖X_i(w − w*)‖ ≤ ‖X_i(w − ŵ_i)‖ + ‖X_i(ŵ_i − w*)‖ ≤ 2√s_i. ∎
* This is the paper's relaxed learner (Def. 3) with a **computable, exact-constant** slack.
* [C04c: coverage 0.910 at δ = 0.1 over 1000 trials; bound held in all 943 feasible cases.]

**Theorem Q2.4 (aggregate RLS ellipsoid; ICL† as its zero-noise limit)** [THM-ours; C04d].
* *Construction.* A_T = Σ X_iᵀX_i (assumed invertible here; otherwise restrict to range A_T), ŵ = A_T⁻¹ b_T,
  ℰ_T := {w : (w − ŵ)ᵀ A_T (w − ŵ) ≤ β}, β := σ² χ²_n(1 − δ).
* *Claims.*
  * (i) P(w* ∈ ℰ_T) = 1 − δ for a fixed (non-adaptive) design.
  * (ii) On that event, ‖X_i(w − w*)‖² ≤ 4β for all w ∈ ℰ_T and all i.
  * (iii) Storage is n(n+1)/2 + n, independent of T.
  * (iv) Ridge RLS gives (A_T + λI)⁻¹ b_T → A_T⁺ b_T as λ → 0. Under Assumption 1 (noise-free consistent data), this is
    the minimum-norm point of {w : A_T w = b_T} = K_T (Prop. 4). The cylinder {w : ‖A_T^{1/2}(w − ŵ)‖² ≤ β} shrinks
    to ŵ + null(A_T) = K_T as β ∝ σ² → 0.
* *Proof.*
  * (i): (ŵ − w*)ᵀA_T(ŵ − w*) = εᵀ P_X ε ~ σ² χ²_n.
  * (ii): X_iᵀX_i ⪯ A_T, plus the triangle inequality in the A_T-norm.
  * (iv): standard limits of Tikhonov regularisation. ∎
* Adaptive designs (the data depend on past estimates, as in RL) need a self-normalised martingale bound instead of
  χ²_n. We do not prove it here [HYP / cite-needed].
* [C04d: coverage 0.893 (binomial standard error 0.0095 around 0.9); the 4β bound held at all tested boundary
  points.]

**Theorem Q2.5 (numerical tolerance: rank truncation)** [THM-ours; C04e].
* *Construction.* Run Prop. 5, but treat singular values ≤ τ of X̄_i = X_i K_{i−1} as zero.
* *Claim.* Every displacement after task i lies in range(K_i), and ‖X_i v‖ ≤ τ‖v‖ for v ∈ range(K_i). Hence
  ‖X_i(w_T − w_i)‖ ≤ τ‖w_T − w_i‖ ≤ 2Bτ if ‖w‖ ≤ B.
* *Proof.*
  * v = K_{i−1} N_i c, where N_i spans singular directions with σ ≤ τ. So ‖X_i v‖ = ‖X̄_i N_i c‖ ≤ τ‖c‖ = τ‖v‖.
  * K_j ⊂ K_i for j ≥ i. ∎
* *Consequence.* Truncated (GPM-style) protection gives **bounded** forgetting, ∝ τ × displacement. The tolerance τ is
  the forgetting/plasticity dial.
* [C04e: max ratio 0.80 ≤ 1 over τ ∈ {1e-2, 1e-4, 1e-6}.]

### 2.5 Answer to Q2

* *Noise-free, affine.* Yes, without data: store (ŵ, null or row basis), switching representation at r = n/2. Storage
  r(n − r + 1) at minimum, which is quadratic for mid-rank (Q6.1).
* *Deep.* Layer-wise subspaces, Σ d_W² at most, no data, but incomplete (E3).
* *Noisy.* Exact solution sets are the wrong object: they are generically empty (Q2.1) and literal ICL† is
  inconsistent (Q2.2). The right representation of "valid historical weights" is a **confidence set built from exact
  sufficient statistics**:
  * per-task slabs: per-task guarantee, storage ∝ T;
  * or the RLS ellipsoid: O(n²), per-task guarantee 4β, revisable, down-datable, and equal to ICL† as σ → 0.
* *Numerical tolerance.* Truncation at τ trades τ·displacement forgetting for plasticity (Q2.5).

### 2.6 What to measure (Q2)

* Coverage of the truth by the stored set (synthetic streams with known w*).
* Per-task in-sample error relative to the bound.
* Storage in reals and bits.
* Condition numbers and rank decisions; error versus recurrence count (consistency).
* Orthonormality drift over ≥ 10³ updates. [C01i: 1.4e-14 at 1000 tasks.]

---------------------------------------------------------------------------------------------------------------------

## 3. Q3 — Can non-linear hierarchical representations turn learning into analytically tractable local problems?

**Theorem Q3.1 (fixed features; RKHS)** [THM-ours].
* *(a) Fixed features.* For f(x) = Wᵀφ(x) with fixed φ ∈ ℝⁿ and squared loss, ICL is matrix-CLR:
  G_t = {W : Φ_t W = P_{Φ_t} Y_t}. One null space ∩ null(Φ_i) is shared by all output columns, so storage is
  n(k + d_out).
* *(b) RKHS.* Let k be strictly positive definite with RKHS ℋ, and suppose the tasks are interpolation constraints
  f(x) = y (noise-free; Assumption 1). Then:
  * K_t = f̂_t + V_t^⊥ with V_t = span{k(x, ·) : x ∈ X_{≤t}} and dim V_t = number of distinct inputs.
  * Any representation of K_t determines the set of distinct inputs, because z ∈ X_{≤t} ⇔ k(z, ·) ∈ V_t.
  * So **exact ICL in a universal RKHS stores the data**: growth ∝ number of distinct experiences.
* *Proof of (b).*
  * Reproducing property: g(x) = ⟨g, k(x, ·)⟩, so {g : g(x) = 0 ∀ x ∈ X_{≤t}} = V_t^⊥.
  * Strict positive definiteness makes the sections of distinct points linearly independent. So if z ∉ X_{≤t}, then
    k(z, ·) ∉ V_t. ∎
* Finite random features (dimension D) restore a finite representation (≤ D²). But the model is then the D-feature
  model, not the kernel model.

**Theorem Q3.2 (layer-local constrained least squares)** [THM-ours; C09c].
* *Setting.* Fix all layers except layer ℓ. Let A_old (columns = protected inputs to layer ℓ) span S. New-sample
  inputs are A_new = A_∥ + A_⊥, split into components in S and in S^⊥. Desired pre-activation targets are T.
* *Claim.* ∃ ΔW with ΔW A_old = 0 and (W + ΔW)A_new = T iff R := T − W A_new satisfies R z = 0 for every z with
  A_⊥ z = 0. In words: on every combination of new samples whose layer input lies in the protected span, the targets
  must agree with the old map. The minimum-norm solution is ΔW = R A_⊥⁺.
* *Proof.* ΔW S = 0 ⇒ ΔW A_new = ΔW A_⊥. Solvability of ΔW A_⊥ = R is exactly the row-space condition
  R(I − A_⊥⁺A_⊥) = 0. ∎
* So given targets (from target propagation, local losses, or analytic decoders), every layer's protected update is a
  closed-form constrained CLR. The non-convexity moves entirely into the choice of targets.

**Theorem Q3.3 (entanglement obstruction)** [THM-ours; corollary of E2a]. If a new input's activations lie in the
protected spans at every layer (x ∈ C(θ⁰)), its output is fixed under all layer-wise protected updates. If the new
task needs a different output there, the inner approximation violates Assumption 1. The remedies are expansion
(Q3.4), protection release (§9), or a lower-layer representation change, which is itself constrained (§5).
[C09c: the in-span sample's target cannot be reached; residual 1.0.]

**Theorem Q3.4 (exact local plasticity by compact-support expansion)** [THM-ours; C09b].
* *(a) Bump gadget.* Let g = h_ℓ(x) differ from every protected representation h_ℓ(x_i). Define
  ψ(h) = relu(1 − (Σ_j relu(h_j − g_j) + relu(g_j − h_j))/ρ), built from 2d+1 ReLUs, with
  ρ < min_i ‖h_ℓ(x_i) − g‖₁. Then ψ = 0 on every protected representation and ψ(g) = 1. So f + cψ fits any target at
  x while leaving protected outputs exactly unchanged.
* *(b) Half-space unit.* A single unit relu(uᵀh + b) can be active at g and silent on P iff g ∉ conv{h_ℓ(x_i)}
  (strict separation of a point from a polytope). In particular this always works if N ≤ d and g is generic, because
  the hull then has measure zero.
* *Proof.* (a) by construction. (b) by the separating hyperplane theorem: silent means uᵀh_i + b ≤ 0 for all i;
  active means uᵀg + b > 0. ∎
* *Trade-off.* Bump units learn exactly but locally (nearest-neighbour-like, growth ∝ novel regions). Wider units
  generalise but must avoid protected representations. [C09b: protected change exactly 0; new output 7.000; a nearby
  unprotected input changes by 5.5.]

**Answer to Q3.**
* Yes, in three precise senses:
  * (1) with a frozen (or E1-protected) encoder, the head is exact CLR;
  * (2) with layer targets, each layer is a closed-form constrained least-squares problem (Q3.2);
  * (3) the top of a ReLU network with fixed activation patterns is linear in its weights, so polyhedral protection
    (E4) keeps it exactly tractable.
* But kernels and other infinitely expressive analytic layers make exact ICL equivalent to storing all data (Q3.1b).
* Analytic tractability buys exactness only *relative to a fixed representation*. Who changes the representation, and
  how, is the hard part (§5).

**Measure.**
* Feasibility rate of the layer-local problems (the fraction of new samples falling inside the protected spans).
* Effective rank of each layer's protected activations versus the data's intrinsic dimension.
* Local versus global generalisation of expansion units: the radius of influence ρ versus the protected nearest-
  neighbour distance.

---------------------------------------------------------------------------------------------------------------------

## 4. Q4 — Rank-driven expansion: growth equals the rank of genuinely novel information?

*Setting.* Paper §3.2. Data Y_t ∈ ℝ^{n×m_t} (or features φ(x)); basis K_t with orthonormal columns; residual
R_t = (I − K_{t−1}K_{t−1}ᵀ)Y_t; append the left singular vectors of R_t whose singular value exceeds τ (τ = 0 in the
noise-free case). Use classical Gram-Schmidt twice (CGS2); see `ICL_PAPER_NOTES` §6.2 and C02f′.

**Theorem Q4.1 (noise-free growth = intrinsic linear rank)** [THM-ours, extends the paper's Remark 4; C02b-d].
* *Claims.* Growth at step t is dim S_t − dim(S_t ∩ Σ_{i<t} S_i). Total growth is dim Σ_{i≤t} S_i.
  * If every experience is generated by a fixed mechanism dictionary M ∈ ℝ^{n×d} (Y_t = M_{J_t} C_t for a subset of
    mechanisms J_t and coefficients C_t of full row rank), total growth = rank(M_{∪ J_t}) ≤ the number of distinct
    mechanisms used.
  * Growth is independent of the number of experiences and of their order; recurrences add 0.
* *Proof.* Grassmann's formula dim(S + S′) = dim S + dim S′ − dim(S ∩ S′), together with the invariant
  range(K_t) = Σ_{i≤t} S_i (paper's induction). ∎
* [C02b: growth sequence equals the Grassmann increments with zeros on recurrences. C02c: order-invariant. C02d: 300
  experiences from 12 mechanisms give 12 columns.]

**Theorem Q4.2 (noisy thresholded expansion)** [THM-ours; C02e].
* *Setting.*
  * Y_t = Y_t⁰ + E_t with ‖E_t‖₂ ≤ η.
  * Decompose Y_t⁰ = Y_∥ + Y_nov, with Y_∥ in the true past span S_old and Y_nov in the novel part, of rank ν_t.
  * Leakage of the stored basis: ρ_t := ‖(I − K Kᵀ) U_old‖ for U_old an orthonormal basis of S_old.
* *Claims.*
  * (i) If τ > η + ‖Y_∥‖ρ_t, at most ν_t directions are added at step t: no spurious growth.
  * (ii) If σ_{ν_t}((I − KKᵀ)Y_nov) > τ + η + ‖Y_∥‖ρ_t, exactly ν_t directions are added: nothing missed.
* *Proof.* R_t = (I − KKᵀ)Y_nov + (I − KKᵀ)Y_∥ + (I − KKᵀ)E_t. The last two terms have norm ≤ ‖Y_∥‖ρ_t + η, and the
  first has rank ≤ ν_t. Weyl's inequality σ_j(A + B) ∈ [σ_j(A) − ‖B‖, σ_j(A) + ‖B‖] gives both claims. ∎
* *Leakage does not self-correct.* Each added block is estimated from noisy data with angle error of order
  (η + leak)/gap (Wedin). Leakage then enters ρ for all future recurrences of those directions. With a frozen basis,
  it is never averaged away (compare Q2.2).
* *Remedy.* Keep the second-moment statistics within the expanded subspace and periodically re-diagonalise
  (O(n²) storage). Or scale τ with the signal norm.
* [C02e: noise level 1e-3. A noise-only threshold (τ = 0.035) gives 14 > 12 columns, i.e. spurious growth from
  leakage. A leakage-aware τ = 0.3 gives 12 columns at angle 1.5e-2 to the true span. Exact-rank expansion reaches
  n = 50.]

**Theorem Q4.3 (counterexamples: growth ≠ intrinsic complexity)** [THM-ours; C02e-g].
* *(a) Noise with exact rank.* If E_t has a density, rank R_t = min(n − k, m_t) almost surely. Growth is
  ∝ number of samples until saturation at n. [C02e: 30/50/50 after 10/50/300 experiences.]
* *(b) Drift along a curve.* S_t = span(v(t)), with v a curve not contained in any proper subspace. Every task is
  one-dimensional, but Σ S_t → ℝⁿ. [C02g: 20 of 20.]
* *(c) Non-linear manifold.* Data on S¹ (intrinsic dimension 1) represented in degree-K Fourier features spans 2K
  dimensions. Linear rank measures the linear span of φ(manifold), not the manifold's dimension. [C02f: 50.]
* *(d) Independent random facts.* Growth = number of facts until n. This is **correct**, not a failure; see Q4.4.

**Theorem Q4.4 (information lower bound)** [THM-ours]. A learner that retains N independent uniformly random b-bit
labels on known inputs must have at least 2^{Nb} distinguishable states, i.e. ≥ Nb bits. Parameter growth is
therefore necessarily linear in the amount of *incompressible* novel information. Sub-linear growth is possible
exactly when experiences are generated by few mechanisms in a representation where they combine **linearly**
(Q4.1). ∎

**Answer to Q4.**
* Rank-driven expansion provably tracks the intrinsic **linear** rank of novel information, independent of the number
  of experiences and their order, under three conditions:
  * the representation linearises the mechanisms (superposition model Y = M_J C);
  * noise is bounded and the threshold exceeds noise plus leakage;
  * there is no drift.
* It fails, with growth ∝ samples or ∝ ambient dimension, under unthresholded noise, drift, or non-linear structure.
* The ideal target is "growth ∝ incompressible information" (Q4.4); linear rank is a proxy that matches it only for
  linear mechanisms.

**Measure.**
* Growth versus experiences versus number of mechanisms (the directive's correlation test).
* Spurious and missed expansions against ground truth.
* Leakage ρ over time.
* Sensitivity to τ.
* Growth on drift and manifold streams as negative controls.

---------------------------------------------------------------------------------------------------------------------

## 5. Q5 — Preserving learned representations while new non-linear representations are discovered

*Setting.* Encoder φ (lower layers) with analytic or protected heads defined on φ(P).

**Theorem Q5.1 (validity of upper-layer sets under encoder change)** [THM-ours; C06c].
* *Claim.* The head's ICL set K^φ = {W : Wᵀφ(x_i) = y_i} remains the correct constraint set after an encoder change
  φ → φ′ iff:
  * φ′(x_i) = φ(x_i) for all i ∈ P; or
  * φ′(x_i) = M φ(x_i) with M invertible and known, in which case K^{φ′} = M^{−ᵀ} K^φ.
* Otherwise protected outputs change by Wᵀ(φ′(x_i) − φ(x_i)) ≠ 0 generically.
* *Proof.* Direct substitution. ∎
* E1 or E4 applied to the encoder is exactly the condition φ′(P) = φ(P).

**Theorem Q5.2 (no finite statistic of old features supports arbitrary new features)** [THM-ours; C06a].
* *Claim.* Let 𝒢 be a class of candidate future features that contains indicators of single points. Suppose a
  statistic of the old data lets one form the joint normal equations (old blocks Σ_i g(x_i)², Σ_i g(x_i)φ(x_i),
  Σ_i g(x_i)y_i) for every g ∈ 𝒢. This is exactly what an analytic learner needs. Then the statistic determines the
  empirical distribution of (x, y): it is equivalent to storing the data up to order.
* *Proof.* With g = 1{x = z}, the blocks give Σ_i g(x_i)² = #{i : x_i = z} and Σ_i g(x_i) y_i (multiplicity and label
  sum at every z). ∎
* *Concrete instance [C06a].*
  * D₁ = {e₁, e₂} with labels (1, 1), and D₂ = {(e₁ ± e₂)/√2} with labels (√2, 0).
  * Both have A = I, B = (1, 1) and yᵀy = 2.
  * With the new feature x₁x₂, the joint solutions differ by 0.53.
* *Restricted classes.* If future features are polynomials of degree ≤ p in the old features, moments up to degree 2p
  suffice. This is exact but costs O(n^{2p}).

**Theorem Q5.3 (zero-padding)** [THM-ours; C06b].
* *Claim.* Augment the old statistics with zeros for new features g: A = [[A_old, 0], [0, 0]], b = [b_old; 0]. Then add
  new data and ridge. The result equals joint ridge on all data iff g(x_i) = 0 for every old sample.
* *Proof.* The joint system differs by the blocks Σ_old φgᵀ, Σ_old ggᵀ and Σ_old g y. These all vanish iff
  Σ_old g² = 0, i.e. g ≡ 0 on the old data. The solution error is
  (A_pad + λ)^{−1}(Δb − ΔA·w_joint). ∎
* [C06b: ReLU feature active on 41% of old samples gives relative gap 3.2e-3. Compact-support feature silent on old
  data gives 7.9e-16.]

**Theorem Q5.4 (linear migration)** [THM-ours; C06c].
* *Claim.* If φ′ = Mφ with M invertible: (A, B) ↦ (M A Mᵀ, M B) gives the joint least-squares solution in the new
  coordinates exactly, and predictions are unchanged (λ = 0, A invertible).
* With ridge λ > 0 and non-orthogonal M, migration is exact for the *new* objective, but predictions change: the
  regulariser is not invariant.
* [C06c: 2e-15 and a prediction change of 3e-15 at λ = 0. At λ = 5: migration exact (3e-14), predictions change by
  0.54.]

**Remedy ladder.**

| remedy | guarantee | cost |
|---|---|---|
| R1 freeze the encoder, or protect it with E1/E4 | exact (φ(P) unchanged) | encoder plasticity limited by DOF (§10) |
| R2 versioned feature groups: new group φ_v silent on P (compact support, or gated off by a protected router with margin) | exact (Q5.3, E1.g) | growth; new features cannot reuse old inputs' regions |
| R3 backfill new features over an archive of raw protected inputs, then re-solve heads from recomputed statistics | exact | O(N·n_x) archive (data storage) |
| R4 invertible linear migration (re-parametrisation, rotation, rescaling) | exact (λ = 0 / orthogonal M) | needs M known |
| R5 backfill on a random subsample of the archive | approximate. Statistical error of the subsampled cross-covariances; matrix-concentration bound not proved here [HYP] | smaller archive |
| R6 distillation / functional regularisation on stored or generated inputs | exact only on the inputs used; otherwise empirical | — |

**Answer to Q5.**
* Exact preservation while representations evolve is possible only through R1 to R4: freeze or protect the old
  computation, add *silent* new features, keep raw data for backfill, or restrict representation changes to known
  invertible linear maps.
* Statistics of old features can never stand in for old data when genuinely new non-linear features appear (Q5.2).
* "Zero-padding" is exact only for silent features (Q5.3).

**Measure.**
* ‖φ′(P) − φ(P)‖ per encoder update.
* Head error induced by encoder change.
* Fraction of new features silent on P.
* Backfill error versus archive size.
* Old-task retention under each remedy.

---------------------------------------------------------------------------------------------------------------------

## 6. Q6 — Avoiding quadratic storage

**Theorem Q6.1 (lower bound)** [THM-ours; reals: proved; bits: sketch].
* *Claim.* The k-dimensional affine subspaces of ℝⁿ form the affine Grassmannian AG(k, n), a manifold of dimension
  (n − k)(k + 1). Any continuous injective encoding into ℝ^s needs s ≥ (n − k)(k + 1). At precision ε, any encoding
  needs ≥ (n − k)(k + 1) log₂(1/ε) − O(1) bits.
* *Proof.* For the dimension: Gr(k, n) has dimension k(n − k), and the offset in the (n−k)-dimensional orthogonal
  complement adds n − k. For reals: invariance of domain; a continuous injection of an open m-ball into ℝ^s with s < m
  is impossible. For bits: a volumetric packing argument on a compact chart, ≍ ε^{−dim} disjoint ε-balls. The
  constants are not derived; this part is a sketch.
* With minimality (Thm P1 in the notes), **exact ICL for generic tasks of protected rank r ≈ n/2 needs Θ(n²) storage
  in the worst case.** Covariance storage (n²/2) is within a factor of about 2 of optimal there.

**Theorem Q6.2 (when exact sub-quadratic storage is possible)** [THM-ours].
* *Claims.* Exact representations of size o(n²) exist in exactly these structural situations, and their storage is
  as stated:
  * (i) Low or co-low rank: n·min(r, n − r).
  * (ii) Coordinate or sparse alignment: if the protected subspace is a coordinate subspace span{e_j : j ∈ U}
    (one-hot addressing, slot memories), an index set suffices, at |U|·log₂ n bits.
  * (iii) Block structure: if the architecture makes the protected space a direct sum over blocks (per-layer,
    per-expert, per-slot, per-head), storage is Σ_b n_b·min(r_b, n_b − r_b). Example: E experts of width d give
    ≤ E·d²/2 instead of (Ed)²/2 for one dense Ed-dimensional map.
  * (iv) Low-rank data: storing the N protected inputs costs N·n, which beats n² when N < n.
* *Proof.* (i)-(iii) are counted by Q6.1 applied per block. (iv) is trivial. ∎
* [C03 C1: with 40 protected tokens and d = 16, a dense map has DOF 0, while four top-1 experts keep 448 DOF. C03 E2:
  slot memory is bit-exact.]

**Theorem Q6.3 (approximation with guarantee)** [THM-ours]. Truncating protected spectra at τ needs n·r_τ storage
(r_τ = number of singular values > τ). Forgetting is ≤ τ·displacement (Q2.5). Generic dense high-rank protected
subspaces cannot be stored exactly in o(r(n − r)) numbers (Q6.1).

**Answer to Q6.**
* Quadratic storage can be avoided **exactly** only by architectural design that keeps protected subspaces low-rank,
  co-low-rank, or aligned with sparse or block structure: routing, slot addressing, factorisation by layer or expert.
* Otherwise one must accept an explicit tolerance τ (Q2.5/Q6.3) or store data.
* Implicit representations (e.g. iterating gradient equations, Prop. 3) do not beat Q6.1. They only move the storage
  into the stored equations.

**Measure.**
* Bits stored per protected sample versus Q6.1.
* r_b per block.
* τ-forgetting curves.

---------------------------------------------------------------------------------------------------------------------

## 7. Q7 — Violations of the shared-multitask-model assumption

### 7.1 Exact (noise-free) detection

The intersection is empty iff the ICL step's constrained optimum is strictly worse than the unconstrained one:
min_{K_{t−1}} L_t > c_t (Prop. 1 contrapositive). This is cheap to compute in CLR: it is the residual of eq. (8).

### 7.2 Noisy detection from sufficient statistics

**Theorem Q7.1 (conflict statistic)** [THM-ours; C05a,c,d].
* *Setting.* Old segment (X_o, y_o), new segment (X_n, y_n), y = X w + ε with ε ~ N(0, σ² I).
  H0: ∃ w with E y_o = X_o w and E y_n = X_n w.
* *Statistic.*
  * Δ := RSS_pool − RSS_o − RSS_n = b_oᵀA_o⁺b_o + b_nᵀA_n⁺b_n − (b_o + b_n)ᵀ(A_o + A_n)⁺(b_o + b_n),
    with A = XᵀX and b = Xᵀy.
  * So it needs only the RLS statistics (plus RSS scalars if σ is estimated).
* *Distribution.*
  * Under H0, Δ/σ² ~ χ²_q with q = r_o + r_n − rank([X_o; X_n]) = dim(row X_o ∩ row X_n).
  * Under H1, Δ/σ² ~ χ²_q(λ) (non-central) with λ = Δ₀/σ², where Δ₀ is Δ evaluated on the noise-free means.
* *Proof.*
  * RSS = yᵀ(I − P)y, so Δ = yᵀ(P_V − P_pool)y. Here P_V projects onto V = range X_o ⊕ range X_n (block-diagonal) and
    P_pool onto range([X_o; X_n]) ⊂ V.
  * The difference of nested projectors is a projector Π of rank Σr − r = q.
  * Under H0 the mean lies in range([X_o; X_n]), so Πμ = 0 and Cochran's theorem gives σ²χ²_q. Under H1 the
    non-centrality is ‖Πμ‖²/σ².
  * The sufficient-statistics formula: RSS = yᵀy − bᵀA⁺b, and the yᵀy terms cancel. ∎
* *Unknown σ.* F = (Δ/q) / (RSS_sep / (m_o + m_n − r_o − r_n)) ~ F(q, ·) under H0. (In econometrics this is known as
  the Chow test; the original citation was not fetched in this session.)
* [C05: Δ from statistics equals Δ from raw data. Type-I error 0.0548 (q = 8), 0.0452 (q = 2, partial overlap),
  0.0503 (F-test), all within ±0.010 of α = 0.05. Power matches the non-central χ² prediction, e.g. 0.504 predicted
  versus 0.495 observed at λ = 8.5.]

**Corollary Q7.2 (forgetting budget = test threshold)** [THM-ours; C05b].
Δ = ‖X_o(w_pool − ŵ_o)‖² + ‖X_n(w_pool − ŵ_n)‖², because each RSS term decomposes by Pythagoras. So the rule
"pool iff Δ ≤ τ" moves the old segment's fitted outputs by at most √τ in ℓ₂. With τ = σ²χ²_q(1−α), the false-conflict
rate is α, and accepted revisions are statistically insignificant. Missed small conflicts are harmless in exactly
this sense. Note that q, the test's degrees of freedom, equals the plasticity overlap of §10.

*Streams.* Use α_t = 6α/(π²t²), which gives family-wise false-alarm probability ≤ α over an infinite stream. The
threshold then grows like log t, so power at fixed λ decays slowly.

### 7.3 Limits and repairs

**Theorem Q7.3 (context-free unresolvability)** [THM-ours]. Let the old and new tasks share the input law p(x) but
have conditional means μ_o(x) ≠ μ_n(x) on a set of positive mass, with mixture weights π_o, π_n. Then every predictor
f(x) has mixture excess squared-loss risk ≥ π_oπ_n E_x(μ_o − μ_n)² over the per-task Bayes risks.
*Proof.* Minimise pointwise: f* = π_oμ_o + π_nμ_n, with excess π_oπ_n(μ_o − μ_n)². ∎
So without a context signal, "never forget either task" is impossible. ICL must then protect (and be obsessed with
the past, Example 1) or revise (and forget).

**Theorem Q7.4 (contextualisation)** [THM-ours; C07c]. Suppose that within each value of an observed context c the
shared-model assumption holds, with per-context solutions w_c. Then in the features φ̃(x, c) = [φ(x); φ(x) ⊗ onehot(c)]
the point (w_shared = 0, v_c = w_c) solves all tasks, so Assumption 1 holds exactly. The min-norm selection puts
shared structure into w_shared. [C07c: task-agnostic Q-regression has regret 12; context-conditioned features solve
both tasks to 1e-16.]

*Mechanism splitting.* If the conflicting tasks have separable input supports and a router can be made exactly
correct on P (with protected updates and margins, E1.g), splitting into separate mechanisms is exact. If the supports
overlap, Q7.3 applies.

### 7.4 Decision rule (per mechanism, per incoming segment)

Inputs: stored mechanism statistics (A_m, b_m, n_m, RSS_m), plus per-segment statistics for revisable segments; the
new segment's statistics; optional context variables; optional re-probe access to old inputs.

1. **Overlap.** Compute q from ranks. If q = 0, pool: the new information is only in novel directions and cannot
   conflict.
2. **Test.** Compute Δ; reject at level α_t (χ²_q if σ is known, F otherwise).
3. **Accept ⇒ pool.** A_m += A_s, b_m += b_s. Guarantees: old fitted outputs move ≤ √τ; false-conflict probability ≤ α_t.
4. **Reject ⇒ diagnose**, in order:
   * (a) *Context.* Re-run the test within each context value. If every within-group test accepts, contextualise
     (Q7.4).
   * (b) *Localisation.* If leverage-weighted residuals concentrate in a region separable in input space, split the
     mechanism with a protected router.
   * (c) *Re-probe.* Collect a small segment on old inputs now and test it against both old and new statistics:
     * probe ≈ new, ≠ old ⇒ **revise**: archive the old statistics as an immutable version and continue from new +
       probe (§9);
     * probe ≈ old, ≠ new ⇒ **quarantine** the new segment: store it, do not integrate, flag it;
     * probe ≠ both ⇒ regime switching: a latent-mode mixture.
   * (d) *None available.* Keep both versions with likelihood weights (a mixture). Never overwrite silently.

*Error rates.*
* Pool step: size α_t; power F_{χ²_q(λ)} at the threshold.
* Each diagnostic test has its own size and power from the same χ²/F theory.
* By a union bound, the probability of a wrong action ≤ Σ (sizes) + (misses at the tested non-centrality).
* Every action is reversible because segment statistics are retained (§9).

**Measure.**
* Conflict rates and their q per mechanism.
* Empirical size and power on synthetic conflicts.
* Forgetting of accepted pools versus √τ.
* Diagnosis accuracy (context, split, revise, quarantine) on streams with known ground truth.
* Regret of the mixture fallback.

---------------------------------------------------------------------------------------------------------------------

## 8. Q8 — Continual RL, POMDPs, autonomous experiential learning

**Theorem Q8.1 (stationary mechanisms satisfy the shared-model assumption under any visitation)** [THM-ours; C07b].
* *Setting.* A realizable conditional model class {p_θ(s′ | s, a)}, i.e. ∃ θ* with p_θ* = P. Tasks have arbitrary
  state-action distributions d_t and loss E_{d_t} E_{s′~P}[−log p_θ(s′ | s, a)] (or any strictly proper scoring rule;
  squared loss for conditional means).
* *Claims.*
  * G*_t = {θ : p_θ(·|s,a) = P(·|s,a) for d_t-a.e. (s, a)} ∋ θ*. So Assumption 2 holds for every visitation sequence.
  * K*_t = {θ : p_θ = P on the union of supports of d_1, …, d_t}.
  * For POMDPs the same holds for the predictive model p_θ(o_{t+1} | history, a), if the environment is stationary
    and the history model is realizable.
* *Proof.* E_{s′~P}[−log p_θ] = H(P) + KL(P ‖ p_θ). This is minimised iff KL = 0 a.e. Then apply Prop. 1 (population
  version). ∎
* *Consequences.*
  * Covariate shift across tasks is harmless.
  * The retained model is *correct* (not merely unchanged) on everything ever visited.
  * In linear-in-features models, the ICL null space K is exactly the set of unidentified (unvisited) directions:
    the epistemic uncertainty that exploration should target.
* [C07b, linear dynamics in 8 features, 4 tasks visiting different non-orthogonal state slices:]
  * ICL keeps every past transition exactly (5.8e-15).
  * Sequential gradient fine-tuning to convergence forgets (error 0.26).
  * dim K = 2 = number of unvisited directions. Error on a fresh visited-span input is 3e-15; on an unvisited one,
    2.4.

**Theorem Q8.2 (what cannot be shared)** [THM-ours; C07c].
* *(a) Values and policies under changing rewards.*
  * If r₁ ≠ r₂ on a state-action pair visited in both tasks, then Q*₁ ≠ Q*₂ there, so a task-agnostic value class has
    G*₁ ∩ G*₂ = ∅.
  * Similarly, if the optimal actions differ at a shared state, there is no common optimal policy.
* *(b) Misspecified models under changing visitation.* If p_θ* ≠ P (the model class cannot represent P), then
  G*_t = argmin E_{d_t} KL depends on d_t. Two different d_t yield different best approximations, so Assumption 2 can
  fail even though the world is stationary. Example: a linear fit to a non-linear mechanism on two disjoint regions.
* *(c) Successor features.* ψ^π is a stationary target only for a fixed policy π. A library of fixed policies with GPI
  is protectable per policy; ψ of an improving policy is not.

**Theorem Q8.3 (bootstrapped targets violate Assumption 1 across iterations)** [THM-ours; C07a].
* One state, reward 1, γ = 0.9, V* = 10. Fitted value iteration's k-th task is "fit V = 1 + γV_k".
* ICL gives K₁ = {1}. Every later target conflicts, so ICL stays at V = 1 forever. Plain iteration reaches 9.948
  after 50 steps.
* So **ICL must never be applied to bootstrapped targets.** Apply it only to grounded, stationary targets:
  transitions, rewards, observed outcomes, Monte-Carlo returns of fixed policies.

*ICL formulation for world models (definition).*
* Mechanisms m = 1..M, each a conditional model p_{θ_m}(s′_{J_m} | parents_m, a) for a subset of state variables
  J_m.
* Each data segment (a task, or a batch in the task-free setting) contributes per-mechanism sufficient statistics.
* Exact noise-free case: CLR-ICL per mechanism, with a shared input null space across outputs.
* Noisy case: RLS posterior plus the χ²-slab or ellipsoid sets of §2.4, with the §7.4 conflict test per mechanism and
  segment. A rejection triggers contextualisation (a regime or context input) or splitting (a new mechanism version).
* Values and policies are **derived**, by planning (MPC, value iteration on the model) for any reward, never stored as
  protected parameters.
* The null space K_m gives the exploration target.

This is the architecture class of Liu et al., *Continual RL by Planning with Online World Models* (ICML 2025 per the
arXiv comment; abstract: a Follow-The-Leader online world model "immune to forgetting by construction" with MPC
planning). Our theorems state when that immunity is exact (Q8.1: realizable, stationary) and when it fails (Q8.2b:
misspecified models with changing visitation; Q8.3: bootstrapping).

*POMDPs.* The protected object is the predictive model. If it uses a learned recurrent encoder, E1.e applies: protect
all hidden states along protected histories (unrolled). Q5 applies to any encoder change. Partial observability does
not break Q8.1 if the predictive model is realizable given the history representation. It does break it if the
representation is lossy: the predictive distribution given a lossy summary depends on the visitation distribution,
which reduces to case Q8.2b.

**Answer to Q8.**
* Yes, for world models of stationary mechanisms (and predictive models of POMDPs) with realizable model classes. The
  shared-model assumption then holds for any exploration distribution.
* No for values, policies and bootstrapped targets, which must be recomputed by planning.
* No for misspecified models under changing visitation, which must be detected (§7) and repaired by expansion or
  contextualisation.

**Measure.**
* Prediction error on held-out transitions of every past task after every task.
* Identified-direction rank versus visitation.
* Per-mechanism conflict rate (non-stationarity detection).
* Planning return on old and new reward functions from the same model.
* Exploration efficiency of null-space-directed exploration versus baselines.

---------------------------------------------------------------------------------------------------------------------

## 9. Q9 — Distinguishing incorrect historical beliefs from knowledge that should be protected

*Taxonomy.* An old estimate can be wrong because of (a) noise, (b) corrupted or misspecified old data, (c) a change
in the world, or (d) context dependence (both are right, in different contexts).

**Theorem Q9.1 (indistinguishability)** [THM-ours].
* *Scenarios.*
  * S1: the world was always w_new, and the old data were corrupted to look like w_old.
  * S2: the world changed from w_old to w_new at the boundary, and the old data are accurate.
* *Claim.* S1 and S2 induce the same joint law of (D_old, D_new). For any decision rule φ,
  P_{S1}(φ = S2) + P_{S2}(φ = S1) = 1.
* *Proof.* The total-variation distance is 0, so P_{S1}(φ = S2) = P_{S2}(φ = S2). ∎
* *Consequences.*
  * Re-probing old inputs now returns w_new in both scenarios. It decides **what to predict now** (revise) but not
    **whether to archive w_old as a valid past regime**.
  * Only provenance (independent verification of the old data when collected, or an external record of change) or a
    prior on change frequency resolves the archival question.
  * In case (d), re-probing *in the old context* returns w_old, so the probe distinguishes (d) from (b)/(c).

**Theorem Q9.2 (protect evidence, not estimates)** [THM-ours; Gauss-Markov standard; C04b].
* Under stationarity with homoscedastic noise, pooled least squares from the accumulated statistics is the best linear
  unbiased estimator (Gauss-Markov). Freezing estimates (ICL†) has variance larger by a factor T under T-fold
  recurrence (Q2.2).
* So "useful knowledge" should be protected as **evidence**: exact sufficient statistics, indexed by provenance. The
  current estimate is a derived quantity, revisable by pooling, with bounded movement per accepted segment (Q7.2) and
  confidence-set membership (Q2.3/Q2.4).
* What must never be overwritten is the evidence and its provenance, not any particular estimate.

**Lemma Q9.3 (down-dating)** [THM-ours]. A merged subspace Σ_i S_i cannot be down-dated.
* Counterexample: (S₁, S₂) = (L₁, L₂) and (S₁, S₂) = (plane, L₂) have the same sum, the plane. Removing S₂ must give
  L₁ in one case and the plane in the other.
* Segment statistics (A_j, b_j) down-date exactly: A ← A − A_j.
* Hence revision (removing discredited segments) requires segment-level storage, which grows with the number of
  revisable segments unless old segments are merged into immutable epochs. Numerical down-dating should use
  per-segment factors to avoid cancellation.

**Theorem Q9.4 (bounded drift: predictor-corrector with inflation)** [THM-ours; extends the paper's Prop. 10].
* *Assumption.* ‖X_i(w*_t − w*_i)‖ ≤ ρ_i(t) (bounded drift measured on task i's inputs).
* *Claim.* On the coverage event of Q2.3, the inflated slabs 𝒮_i(t) = {w : ‖X_i(w − ŵ_i)‖ ≤ √s_i + ρ_i(t)} contain the
  *current* truth w*_t.
* *Proof.* Triangle inequality. ∎
* The forgetting this permits on task i is exactly the drift budget ρ_i(t). That is the precise sense in which the
  learner "forgets what the world forgot".

**Answer to Q9.**
* Yes, in a statistical sense:
  * noisy beliefs are revised automatically, and optimally, by pooling evidence;
  * systematic conflicts are detected with controlled error rates (§7);
  * context dependence is distinguished by conditional tests and context-specific re-probing;
  * world change versus corrupted history is **not** identifiable from data alone (Q9.1). The architecture therefore
    needs re-probing (to decide current predictions) and provenance (to decide archival).
* All revisions are reversible if segment statistics and versions are kept. That is incompatible with merged-subspace
  storage (Q9.3).

**Measure.**
* Revision accuracy on streams with known corruption, drift or context.
* False-revision rate.
* Time to correct after a change.
* Storage of segment statistics versus horizon.

---------------------------------------------------------------------------------------------------------------------

## 10. Q10 — Persistent plasticity while preserving all useful capabilities

**Theorem Q10.1 (no plasticity loss under Assumption 1)** [THM-ours; C09d]. Under Assumption 1 for the whole stream,
exact ICL reaches the optimum of every new task: K_t ∩ G_{t+1} ≠ ∅ (Prop. 1). This holds even when K_t is a single
point; that point then already solves all future tasks.
* *Corollary.* For exact ICL, "saturation of the protected subspace" blocks learning **only** when Assumption 1 fails
  for the next task, either through a genuine conflict or through insufficient capacity (the joint problem is
  infeasible in the model class).
* So plasticity loss in exact ICL is a capacity or conflict phenomenon, and the remedies are §7 and expansion.
* [C09d: with dim K = 0, a compatible task has loss 3e-25 and a conflicting one 3.33.]

**Theorem Q10.2 (DOF accounting)** [THM-ours].

| setting | DOF |
|---|---|
| CLR | dim K_t = n − rank(X_{≤t}) |
| usable DOF for task t+1 | rank(X_{t+1}K_t) |
| overlap (directions where task t+1 can only agree) | q_{t+1} = rank X_{t+1} − rank(X_{t+1}K_t) = dim(row X_{t+1} ∩ row X_{≤t}), the same q as in Q7.1 |
| layer-wise (E1) | Σ_W d_out,W·(d_in,W + 1 − r_W); dense layers saturate at ≈ d_in + 1 generic protected samples; attention at (d+1)/L sequences |
| polyhedral (E4) | per unit d + 1 − rank(ĥ_{A_k}); saturation ≈ (d+1)/p |
| top-1 MoE | Σ_e d_out(d + 1 − r_e) |

[C03 B2, C1, F1-F2.]

**Theorem Q10.3 (when expansion is unavoidable)** [THM-ours].
* *(a) Linear-in-parameters models.* For f = Wᵀφ(x) with φ ∈ ℝⁿ: N > n protected samples with targets that have a
  density are unrepresentable almost surely. Before expansion, this needs at least rank((I − P_Φ)Y) new silent feature
  directions.
* *(b) Smooth models.* For any C¹ parametrisation θ ∈ ℝᵖ ↦ (f(x_i; θ))_{i≤N} ∈ ℝ^{N·d_out} with p < N·d_out, the image
  has Lebesgue measure zero (Sard / mini-Sard). So generic targets are unreachable, Assumption 1 fails, and expansion
  is necessary.
* *(c) Incompressible information.* Q4.4.

**Theorem Q10.4 (exact plasticity renewal)** [THM-ours; C09a, C03 G1].
* *(a)* A unit with all outgoing weights zero can have its incoming weights changed arbitrarily without changing f
  anywhere.
* *(b)* A ReLU unit dormant on P (pre-activation ≤ 0 on all protected samples) can have:
  * its outgoing weights changed arbitrarily; and
  * its incoming weights changed within {Δ : (w + Δ)ᵀĥ_i ≤ 0 ∀ i ∈ P},

  with protected outputs exactly preserved. *Dormant = free capacity.*
* *(c)* Exact freeing of a live unit. Let A(P) ∈ ℝ^{N×H} hold the protected activations of a layer feeding a linear
  map V. Unit k's outgoing contribution can be redistributed onto the other units with exact preservation iff its
  activation column a_k lies in span{a_j : j ≠ k}. Then V′_{:,j} = V_{:,j} + V_{:,k}c_j and V′_{:,k} = 0, where
  a_k = Σ_j c_j a_j. After that, (a) applies.
  * The maximal number of simultaneously freeable units is H − rank A(P). In any layer wider than the number of
    protected samples, H − N or more units can be exactly recycled.
  * *Proof.* V A(P)ᵀ is unchanged iff Σ_j ΔV_{:,j} a_jᵀ = 0. With ΔV_{:,k} = −V_{:,k}, this is solvable iff a_k is in
    the span of the others. Repeat on a column basis complement. ∎
* *(d) Costs and caveats.*
  * After re-initialisation, the next layer's protected activation matrix changes in column k. So exact *subsequent*
    protection needs the protected inputs or activations to recompute it (data-like storage), or the unit must be kept
    dormant on P by construction.
  * Recycling (ReDo / continual-backprop style) of a unit that is active on P with non-zero outgoing weight, *without*
    redistribution, changes protected outputs.
* [C09a: 44 = 64 − 20 units freed and re-initialised; protected change 1.2e-15. C03 G1: the plasticity-recovering path
  is an instance.]

**Answer to Q10.**
* Plasticity is never lost by exact ICL while the shared-model assumption holds (Q10.1). It is lost by
  inner-approximate protection (E3), which saturates at the rank of the protected activations.
* It can be renewed **exactly** by:
  * (i) dormant units and polyhedral freedom (E4, Q10.4b);
  * (ii) redistribution-and-recycling in layers wider than the protected rank (Q10.4c);
  * (iii) silent expansion (Q3.4, Q5.3);
  * (iv) releasing protections deemed obsolete by §9 (needs segment statistics).
* Expansion is unavoidable exactly when protected constraints exceed parameter count generically (Q10.3b) or
  information is incompressible (Q4.4).

**Measure.**
* Free and usable DOF and overlap q per task.
* Dormant fraction *on the protected set* (not on recent data).
* Freeable units H − rank A(P).
* Fresh-task adaptation speed versus a re-initialised network.
* Area under the learning curve over ≥ 100 tasks.
* Growth versus novel information.

---------------------------------------------------------------------------------------------------------------------

## 11. Part 3 questions 2, 7 and 10

* **P3-Q2** (exact null-space learning on hierarchical neural memory with plasticity). Yes:
  * E1 (exact, any step), E4 (more DOF with sparse ReLU codes), E1.f/E1.g (bit-exact slots and exact routing with
    margins);
  * plasticity via Q10.4 and silent expansion (Q3.4);
  * capacity is the protected activation rank, so sparsity and routing are the levers (Q6.2, Q10.2).
* **P3-Q7** (preserve computations exactly while shared representations evolve). Only if the protected activations
  of every downstream consumer are unchanged, or migrated by a known invertible linear map (Q5.1, Q5.4). Otherwise raw
  data must be kept for backfill (Q5.2), or new representations must be silent on protected inputs (Q5.3).
  "Evolving shared representations" and "exact preservation" are compatible only through versioning.
* **P3-Q10** (a learning operator with provable retention invariants). The **protected displacement operator**:
  * Definition: 𝒪(ΔW) = ΔW·P_W^⊥ for every trainable W (or the polyhedral projection of E4), applied to the total step
    of any optimiser, including decay and momentum.
  * Invariants, provable under E1's hypotheses:
    * (I1) strong ERI on P, in exact arithmetic;
    * (I2) projectors remain valid forever (E1-ii);
    * (I3) storage is bounded by Σ_W d_W² independent of N and T;
    * (I4) floating-point drift ≤ c·ε·Σ‖ΔW‖·‖a‖ times downstream amplification (E5).
  * The hypotheses break with: BatchNorm in training mode or running statistics; unprojected element-wise parameters;
    unprojected optimiser transformations; soft gating or softmax growth; routing additions without margins; shared
    parameters with uses missing from S_W; non-deterministic kernels (for bit-exactness).

---------------------------------------------------------------------------------------------------------------------

## 12. Implications for a practical ICL-based architecture for CAM

The five most important:

1. **Protect evidence, not estimates.**
   * For every analytically tractable component (world-model mechanisms, outcome, reward and applicability heads),
     keep exact sufficient statistics (A, b, counts, RSS) per mechanism and per provenance segment. Derive weights
     from them.
   * This gives joint-training equivalence under Assumption 1 (Prop. 4), optimal revision under noise (Q9.2),
     conflict tests computable from the statistics (Q7.1), and exact down-dating of discredited data (Q9.3).
   * Literal ICL† (freezing solution sets or estimates) is the zero-noise limit (Q2.4). On noisy, recurring CAM data
     it is inconsistent (Q2.2) and almost surely infeasible (Q2.1).
2. **Exact retention in neural modules is an algebraic invariant on a protected sample set, applied to the final
   displacement.**
   * Use layer-wise (or ReLU-polyhedral) projection of the total optimiser step for every parameter on the protected
     path: biases, norms, routers, embeddings.
   * No BatchNorm in training mode, explicit routing margins, float64 or bit-exact structural isolation where
     "12-nines" claims are made.
   * It does not cover unprotected inputs or generalisation (E2). Those need measured retention: span residuals and
     held-out old-task tests, reported separately from the guarantee.
3. **Capacity, not storage, is the binding constraint, and sparsity is the lever.**
   * Dense layers saturate after about fan-in protected samples.
   * Sparse activations (E4: ×1/p), per-expert routing (E1.g, Q6.2) and slot addressing (E1.f, bit-exact) multiply
     exact capacity and keep storage sub-quadratic.
   * Expansion must be rank-driven with noise- and leakage-aware thresholds (Q4.2). Growth then tracks linear novelty,
     not experience count, and only where mechanisms combine linearly in the representation (Q4.1, Q4.3).
4. **Representation learning must be versioned.**
   * Any lower-layer change invalidates upper-layer ICL sets unless protected activations are preserved or migrated
     linearly (Q5.1).
   * Stored statistics cannot backfill new non-linear features (Q5.2). Zero-padding is exact only for silent features
     (Q5.3).
   * So: immutable encoder versions; new feature groups silent on protected inputs, or routed with margins; and a
     raw-experience archive where exact backfill is needed. Heads are re-solved analytically from statistics.
5. **Apply ICL only where the shared-model assumption can hold, and route violations explicitly.**
   * Stationary, realizable mechanisms satisfy it under any exploration (Q8.1). Values, policies and bootstrapped
     targets never do (Q8.2-Q8.3). Compute them by planning on the protected world model.
   * For every incoming segment, run the per-mechanism Δ test (Q7.1) with α-spending. Pool when accepted (forgetting
     ≤ √τ). Otherwise contextualise, split, revise-with-archive, or quarantine (§7.4), with re-probing and provenance
     as the only ways to adjudicate history (Q9.1).

Further implications:
* (6) Plasticity can be renewed exactly by redistributing and recycling units in layers wider than the protected rank
  (Q10.4). Dormant-on-protected units are free capacity. "Loss of plasticity" under exact ICL signals capacity or
  conflict, not an optimiser pathology (Q10.1).
* (7) The ICL null space of a world model is the epistemic-uncertainty subspace: it is a principled exploration target
  (Q8.1).

## 13. Consolidated measurement list (for the experimental-design team)

* Retention:
  * per-task in-sample retention (guaranteed quantities) versus held-out retention (unguaranteed);
  * span residuals r_ℓ;
  * float32/float64 drift;
  * routing re-assignments.
* Statistics:
  * coverage of the truth by the stored confidence sets;
  * conflict-test size and power;
  * revision accuracy;
  * false quarantine rate.
* Plasticity:
  * free, usable and overlap DOF per task;
  * dormant-on-P fraction;
  * freeable units;
  * fresh-task adaptation versus a re-initialised network.
* Growth:
  * parameters versus experiences versus mechanisms versus incompressible bits;
  * spurious and missed expansions;
  * leakage ρ.
* Storage:
  * reals and bits per protected sample versus the Q6.1 bound;
  * segment-statistics storage versus horizon.
* RL:
  * held-out transition error per past task;
  * identified rank versus visitation;
  * planning return on old and new rewards from one model.

## 14. Open questions (also appended to `kb/open_questions.md`)

* Self-normalised (adaptive-design) version of Q2.4 for RL data streams, with explicit constants.
* Tight capacity law for polyhedral protection on realistic (non-Gaussian) activations, and a storage-efficient exact
  form between the margin budget and storing all activations.
* Non-asymptotic leakage dynamics for thresholded expansion with periodic re-estimation (Q4.2 remedy).
* A matrix-concentration bound for subsampled backfill (remedy R5).
* Whether ICL-complete exact updates (paths through K beyond Θ_P, E3c) can be made storage-bounded for ReLU networks.
