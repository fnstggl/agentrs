# The Ideal Continual Learner: reading notes, reconstructed proofs, errata

Author: ICL-MATH (CLR lab), 2026-12-08. Scope: directive Part 4 (mathematical side) plus Part 3 questions 2, 7 and 10.
Companion files: `ICL_EXTENSIONS.md` (answers to the ten Part-4 questions), `checks/` (numerical checks),
`checks/RESULTS.md` (recorded outputs).

Tags (README rule 5): `[PR]` peer-reviewed source, `[PP]` preprint, `[THM-src]` a result stated (and, where noted, proved)
in the paper, `[THM-ours]` derived or proved here, `[EMP-ours]` numerical check run here (id `Cxx`, see
`checks/RESULTS.md`), `[HYP]` not established. "We could not verify" is said explicitly where it applies.

---------------------------------------------------------------------------------------------------------------------

## 0. Source and verification

* **Paper** [PR]: Liangzu Peng, Paris Giampouras, René Vidal, *The Ideal Continual Learner: An Agent That Never
  Forgets*, Proceedings of the 40th International Conference on Machine Learning, PMLR 202:27585-27610, 2023.
  Fetched on 2026-12-08: the PMLR landing page `https://proceedings.mlr.press/v202/peng23a.html` (title, authors,
  pages 27585-27610, publication date 2023-07-03) and the PMLR PDF `.../peng23a/peng23a.pdf` (26 pages including
  appendices A-H).
* **arXiv** [PP]: arXiv:2305.00316 (v1 2023-04-29, v2 2023-06-08). We fetched the abstract page and the full LaTeX
  e-print (main text plus appendix). All derivations below were read from the LaTeX source. We cross-checked the
  source against the PMLR PDF by extracting its text with a script. Both have the same numbering: Assumptions 1-3,
  Definitions 1-3, Propositions 1-10, Theorems 1-3, Remarks 1-7, Example 1, appendices A-H with H = proofs. They also
  have the same constants, e.g. the "3ζ" in the proof of Theorem 2. Numbering below follows PMLR.
* The e-print archive also contains `SharedMultitaskModelAssumption.tex`. This is an uncompiled draft stub titled
  "On The Assumption of Shared Multitask Models for Continual Learning", with an empty abstract and section heading
  "11". It defines a "Union-of-Tasks Models" assumption: K models, each task solved exactly by one of them. It is
  **not part of the paper** and contains no results. We mention it only because it shows the authors were
  considering exactly the relaxation we develop in `ICL_EXTENSIONS.md` §7 (mechanism splitting).
* A secondary source we partially verified: Shalev-Shwartz, Shamir, Srebro, Sridharan, *Stochastic Convex
  Optimization*, COLT 2009. We fetched the PDF from the COLT 2009 site and extracted its text. Its Theorem 5 is the
  source of the paper's uniform-convergence rate (see §6.1).

---------------------------------------------------------------------------------------------------------------------

## 1. Exact problem setup (paper §2.1)

* Tasks t = 1..T. Task t has data D_t and an objective L_t(w; D_t) over a **hypothesis space W ⊂ R^n shared by all
  tasks**. The paper says "while each task could have a different hypothesis space, we trade this generality for
  simplifying the presentation".
* G_t := argmin_{w ∈ W} L_t(w; D_t) is the **set** of global minimisers of task t (eq. 1).
* "Continual learning" means solving the tasks sequentially (task 1 first) and finding a ground truth in W that
  minimises **all** losses. An algorithm that does so "never forgets". Forgetting is therefore defined in a binary,
  global-optimality sense: a learner that solves task 1 sub-optimally has "forgotten" it from the start.
* In §4 the data are random. D_t holds m_t i.i.d. samples d_ti ~ 𝒟_t, L_t is the empirical mean of a per-sample loss
  ℓ_t (eq. 11), and G*_t := argmin_{w∈W} E_{d~𝒟_t} ℓ_t(w; d) (eq. 12).
* **Task identity is used.** ICL needs to know which data belong to which task during training, so it can form G_t.
  The paper argues ICL is "task-agnostic" by treating each incoming batch as a task (App. B.1). It admits this makes
  T very large, and (our remark) it makes Assumption 1 much stronger at the batch level; see §8. At test time no task
  identity is needed: one model w ∈ K_T serves all tasks.

## 2. The shared-multitask-model assumption

* **Assumption 1 (Shared Multitask Model†)** [THM-src]: ∩_{t=1}^T G_t ≠ ∅, i.e. the **empirical** tasks share a common
  global minimiser. The paper says it generalises the assumptions of Evron et al. (COLT 2022, continual linear
  regression) and Peng & Risteski (NeurIPS 2022). (Peng & Risteski is a different Peng: Binghui Peng and Andrej
  Risteski, per the paper's bibliography.) The paper also says it "might be relaxed into the existence of approximate
  common global minimisers; we do not pursue this idea here."
* **Assumption 2 (Shared Multitask Model)** [THM-src]: ∩_t G*_t ≠ ∅ (population version).
* The paper notes that neither assumption implies the other for finite m_t.
* **Consequence we add** [THM-ours, proved in `ICL_EXTENSIONS.md` Thm Q2.1; EMP-ours C04a]: for linear regression with
  noise that has a density, Assumption 1 holds almost surely iff rank([X_1;...;X_T]) = Σ_t rank(X_t). That is, the
  tasks' row spaces must form a direct sum. Any recurrence of a direction, or m_t ≥ n with T ≥ 2, makes the
  intersection empty almost surely. Assumption 1 therefore effectively means **noise-free or interpolation-regime
  data**, and §6.2 shows this collides with the paper's own generalisation theory.

## 3. The Ideal Continual Learner

### 3.1 Definitions

* **Definition 1 (ICL†)** [THM-src]: K_0 := W. For t = 1, 2, ..., T: K_t ← argmin_{w ∈ K_{t-1}} L_t(w; D_t) (eq. 2).
  K_t is a **set**, the knowledge representation. The † marks that the learner has "not been proved (until §4) to be a
  learner in the statistical learning sense".
* **Definition 2 (ICL)**: the same recursion with population risks, K*_t ← argmin_{w ∈ K*_{t-1}} E_{𝒟_t} ℓ_t.
* The paper calls the learner "ideal" because it is **not realisable** in general ("Computing the entire set K_1 of
  global minimizers is hard enough, let alone constraining over it, recursively!").
* Monotonicity: W = K_0 ⊃ K_1 ⊃ ... ⊃ K_T.
* Remarks we add [THM-ours]:
  1. Without Assumption 1, K_t can be **empty** when the infimum over K_{t-1} is not attained (non-closed K_{t-1}, or
     a non-coercive L_t). The recursion is then undefined. Closed K_{t-1} and continuous coercive L_t suffice for
     attainment.
  2. The paper never says *which point* of K_T is deployed. Every point of K_T has the same empirical losses, but
     points differ arbitrarily on inputs outside the training data. The selection rule (e.g. minimum norm) is an
     essential, unspecified part of any implementation (see §5.5 and `ICL_EXTENSIONS.md` Thm E2).

### 3.2 Proposition 1 (Sufficiency) [THM-src, proof in App. H; reconstructed and checked]

*Statement.* Under Assumption 1, K_t = ∩_{i≤t} G_i for every t ≤ T. Hence every w ∈ K_T minimises every task.

*Proof (reconstructed).* Induction. K_1 = argmin_W L_1 = G_1. Assume K_{t-1} = ∩_{i<t} G_i.
* Let c_t := min_W L_t. Since K_{t-1} ⊂ W, inf_{K_{t-1}} L_t ≥ c_t.
* Assumption 1 gives ∩_{i≤T} G_i ≠ ∅, hence ∩_{i≤t} G_i ≠ ∅ (monotonicity in t). So some w ∈ K_{t-1} ∩ G_t attains
  c_t.
* So the minimum over K_{t-1} equals c_t, and it is attained exactly on K_{t-1} ∩ G_t = ∩_{i≤t} G_i. ∎

Note: the assumption is needed for every prefix; the stated version for T implies it.
[EMP-ours C01a: relative residual 1e-15 on every past task, noise-free continual linear regression (CLR), n=60, T=8.]

### 3.3 Minimality (paper §2.2, informal) and a corrected formal version

*Paper's argument* [THM-src, informal]:
* Suppose the information I_1 stored after task 1 does not "reveal" that some ŵ ∈ G_1 ∩ G_2 is optimal for task 1.
  Then the learner cannot discover that ŵ solves both tasks. It must either declare Assumption 1 violated or forget.
* Storing a proper subset of K_t may exclude minimisers of future tasks.
* Conclusion: one must store K_t "or its equivalent information"; K_t is minimal.
* The paper also says Peng & Risteski (2022) made a similar argument for two-layer networks.

*Gap.* The argument assumes the learner must either output the set K_t or **detect** violations of Assumption 1.
A learner that outputs a point, and is only required to be correct *under the promise* that Assumption 1 holds, can
use the promise itself as information. Toy example: W = {a, b}, and two histories with K = {a, b} and K' = {a}. The
rule "output a if a ∈ G_next, else b" is correct for both histories without storing which one occurred. In the
G_next = {b} case the second history violates Assumption 1, so any output is acceptable there.

**Theorem P1 (minimality, corrected)** [THM-ours; EMP-ours C08]. Suppose the task class can realise, as arg-min sets,
all singletons and all two-point sets (finite W), or all affine lines (linear regression).
* (a) *Set-valued learner, or a learner that must also detect violations of Assumption 1:* the memory must determine
  K_t exactly.
* (b) *Point-valued learner under the promise of Assumption 1:* two histories can share a memory state iff their
  K-sets are comparable (one contains the other). The minimal number of memory states after one task is therefore
  the size of a minimum chain cover of the family of possible K-sets.
* (c) Consequences:
  * For finite W with |W| = n, (b) gives C(n, ⌊n/2⌋) states, versus 2^n − 1 for exact storage. That is
    log2 C(n, n/2) = n − ½ log2 n − O(1) bits instead of about n bits. **The paper's claim is right up to O(log n)
    bits**, and exactly right once violation detection is required.
  * For CLR, two distinct affine subspaces of the same dimension are never nested. So the memory must be injective on
    each dimension stratum of the affine Grassmannian. Any continuous encoding then needs at least (n−k)(k+1) real
    numbers for a k-dimensional K_t (Thm Q6.1).

*Proof.*
* (a) For a set-valued learner this is immediate. For violation detection, take w in the symmetric difference of
  K ≠ K' and the continuation task G = {w}. Assumption 1 holds after one history but fails after the other, yet the
  learner's response is the same.
* (b) Necessity: let K, K' be incomparable. Pick w ∈ K \ K' and u ∈ K' \ K. Take a continuation G with K ∩ G = {w}
  and K' ∩ G = {u}: G = {w, u} for finite W, or the line through w and u for CLR. The line is realised by a rank
  n−1 least-squares task with null space span(u − w); an affine subspace that contains two points of a line contains
  the whole line. Assumption 1 holds for both histories, so the required outputs differ, but the memory and data are
  identical.
* (b) Sufficiency for a chain: output a point of the smallest member of the chain that still meets the continuation
  sets. If the true K is any member, that point lies in it, because chains are closed under intersection with a
  common set.
* (c) Dilworth's theorem, with the width of the Boolean lattice from Sperner's theorem. Brute force for n = 3, 4 in
  C08 gives 3 and 6 states versus 7 and 15. ∎

## 4. Optimisation-side results (paper §2.3-2.4)

### 4.1 Proposition 2 (ICL† as inequality-constrained learning) [THM-src; proof "immediate" in paper]

*Statement.* Under Assumption 1, step t of ICL† is equivalent to

    min_{w∈W} L_t(w)  s.t.  L_i(w) ≤ c_i,  i < t,

with c_i = min_W L_i ("computed during solving previous tasks"). "≤" may be replaced by "=".

*Proof.* {w ∈ W: L_i(w) ≤ c_i ∀ i<t} = ∩_{i<t} G_i = K_{t-1} by Prop. 1. The value L_i ≥ c_i holds on W. ∎

*Comments* [THM-ours]:
1. The constraint set has **no strictly feasible point**, because L_i < c_i is impossible. Slater's condition fails,
   so Lagrangian duality / KKT-based solvers have no constraint qualification. A commented-out passage in the LaTeX
   source makes this point too. This is the formal reason a relaxation is needed (Definition 3).
2. c_i must be the **exact global minimum**. For non-convex deep models it is unavailable, so the deep-learning
   analogue (GEM-style constraints with c_i = achieved loss) is a different object. The paper states this for
   Lopez-Paz & Ranzato 2017.
3. Without Assumption 1, the minimum ICL attains at step i over K_{i-1} differs from c_i. A relaxed learner then needs
   each task's unconstrained minimum separately; the commented-out appendix text acknowledges this.

### 4.2 Proposition 3 (gradient-equation form) [THM-src; the proof is commented out in the source; reconstructed]

*Statement.* If each L_i is convex and differentiable and W = R^n, then under Assumption 1, step t is equivalent to
min L_t s.t. ∇L_i(w) = 0 for i < t.

*Proof.* For convex differentiable L_i on R^n, ∇L_i(w) = 0 ⇔ w ∈ argmin L_i = G_i. G_i is non-empty by
Assumption 1. Hence the feasible set is ∩_{i<t} G_i = K_{t-1}. ∎

*Remark 2 (K_t = gradient equations).* Storing the equations preserves K_t. For least squares these are the normal
equations X_i^T X_i w = X_i^T y_i. Stacking them costs O(Σ_i n·r_i). Under Assumption 1 they can be **summed**
(Prop. 4 with α_i = 1) into one n×n system: the recursive-least-squares (RLS) statistics (A, b).

### 4.3 Proposition 4 (ICL† = multitask learner) [THM-src; proof in App. H; reconstructed and completed]

*Statement.* For any α_1..α_t > 0, under Assumption 1, K_t = argmin_{w∈W} Σ_{i≤t} α_i L_i(w).

*Proof.*
* Lower bound: min Σ_i α_i L_i ≥ Σ_i α_i c_i.
* Every ŵ ∈ ∩_{i≤t} G_i attains this bound, so ∩ G_i ⊂ argmin.
* Conversely, if w̄ is a minimiser, then Σ_i α_i (L_i(w̄) − c_i) = 0. Every term is non-negative and every α_i > 0, so
  L_i(w̄) = c_i for all i, i.e. w̄ ∈ ∩ G_i.

The App. H proof states only the first inclusion explicitly ("attained exactly when each objective is minimised");
the converse needs α_i > 0 strictly. ∎
[EMP-ours C01c: the min-norm point of K_T equals the min-norm weighted multitask solution to 3e-15 for random α.]

*Significance.* Under Assumption 1, ICL is joint training. Its only added value is that K_t may admit a compact
sequential representation. Without Assumption 1, the weighted multitask solution depends on α and differs from ICL.

### 4.4 Remark 1 (K_t = loss + data) [THM-src]

Storing all data and losses recovers K_t via Prop. 2. Rehearsal with full memory therefore trivially prevents
forgetting.

---------------------------------------------------------------------------------------------------------------------

## 5. §3.1 Continual linear regression (CLR)

### 5.1 Setup [THM-src]

* D_t = (X_t, y_t) with X_t ∈ R^{m_t×n}, and L_t = ‖X_t w − y_t‖².
* G_t = {w: X_t^T X_t w = X_t^T y_t} = X_t^+ y_t + null(X_t). This is an affine subspace; equivalently
  G_t = {w : X_t w = P_{X_t} y_t}.
* Following Evron et al. 2022, **every X_t is assumed rank-deficient**. With full column rank the task has a unique
  solution, which by Assumption 1 solves all tasks.
* Evron et al.'s method projects successively onto G_t. It can be implemented by SGD's implicit bias and is
  "memoryless" (stores only the current estimate). Per the paper, it may forget catastrophically in the worst case
  ("[Evron et al. 2022, Theorem 7]"). We did not verify that theorem.

### 5.2 Proposition 5 (ICL† implementation for CLR) [THM-src; reconstructed and reproduced]

Store (ŵ_t, K_t): a particular common solution, and an orthonormal basis of ∩_{i≤t} null(X_i).

    init:   K_0 = I_n, ŵ_0 = 0            (equivalently: SVD of X_1, ŵ_1 = X_1^+ y_1, K_1 = basis of null(X_1))
    step t: X̄_t = X_t K_{t-1}                                   (m_t × k_{t-1})
            â_t = X̄_t^+ (y_t − X_t ŵ_{t-1})                     (min-norm LS solution, eq. 8)
            ŵ_t = ŵ_{t-1} + K_{t-1} â_t
            K_t = K_{t-1} · ONB(null(X̄_t))

*Proof (completed).*
1. w ∈ K_{t-1} ⇔ w = ŵ_{t-1} + K_{t-1} a. So eq. (7), min over K_{t-1}, is equivalent to eq. (8), min over a.
2. The minimisers of (8) form â_t + null(X̄_t).
3. Since K_{t-1} has orthonormal columns, K_{t-1} a ∈ null(X_t) ⇔ a ∈ null(X̄_t). Hence
   range(K_{t-1} N) = null(X_t) ∩ range(K_{t-1}) = ∩_{i≤t} null(X_i), where N = ONB(null(X̄_t)).
4. (K_{t-1}N)^T (K_{t-1}N) = N^T N = I, so orthonormality is preserved.
5. Under Assumption 1, ŵ_t ∈ G_t (Prop. 1).

*Additions* [THM-ours]:
* **Without Assumption 1** the recursion still computes Definition 1 exactly: K_t = argmin over K_{t-1}. It just no
  longer equals ∩ G_i.
* Cost per step: O(m_t k_{t-1}² + n k_{t-1} k_t). Storage n(k_t + 1).
* **Dual form.** Store instead Q_t, an ONB of the protected row space Σ_{i≤t} row(X_i). The update
  Q_t = orth([Q_{t-1}, (I − Q Q^T) X_t^T]) is **exactly the continual-matrix-factorisation update of §3.2 applied to
  the rows X_t^T**. The CLR null-space intersection and the CMF subspace sum are the same computation, which is a
  concrete instance of Remark 5 ("Grow = Shrink"). The particular solution updates identically, because both forms
  choose the minimum-norm correction in range(K_{t-1}) = range(Q_{t-1})^⊥.
  [EMP-ours C01d: primal and dual iterates agree to 2e-15.]

*Numerics found while reproducing* [EMP-ours C01]:
* **Rank decisions must use an absolute tolerance tied to ‖X_t‖, not to ‖X̄_t‖.** In Example 1, X̄_2 = X_2 K_1 is zero
  up to round-off. A relative cutoff on X̄_2 then treated round-off as rank, and gave ‖ŵ_2‖ ≈ 7e15. An absolute
  tolerance of 1e-10·max(m,n)·‖X_t‖₂ fixes it.
* Long horizon: 1000 rank-1 tasks in R^300 whose rows span a 250-dimensional subspace. This gives exactly 250 novel
  rows, dim K = 50, max |K^T K − I| = 1.4e-14 and max relative residual 2.5e-14, with or without re-orthogonalisation
  (Householder null-space updates). The paper's footnote that SVD-based extreme singular vectors are computed
  "iteratively and therefore inexactly" is not the binding issue; the rank tolerance is.

### 5.3 Proposition 6 (OGD ≈ ICL†, informal) and Propositions 8-9 (App. C) [THM-src; checked]

* **OGD for CLR** (eq. 9 / 27): w⁺ = w − γ K_{t-1} K_{t-1}^T h, with h = 2 X_t^T(X_t w − y_t). The projector onto
  (range ∇F_{t-1})^⊥ = ∩ null(X_i) = range(K_{t-1}) is K_{t-1}K_{t-1}^T (eq. 26, proved by linear algebra in App. C).
* **Prop. 8**: if the iterate after task t−1 is a common minimiser w̃_{t-1} ∈ K_{t-1}, each OGD step equals one GD step
  on (8), with w̃_{t-1} as the particular solution. Proof (App. C): w^(k) = w̃ + K a^(k) is invariant and
  K K^T h = K ḡ. With a suitable step size GD converges, so OGD converges to a minimiser of (7). Correct.
  [EMP-ours C01e: iterate gap 1.5e-15 over 2000 iterations; converged residual 0.]
* **Prop. 9**: without that hypothesis, OGD is GD on min_a ‖X_t(w̃_{t-1} + K_{t-1} a) − y_t‖², which is "approximately"
  ICL†. The approximation quality is stated only qualitatively. We make it precise in two ways.
* **Error freezing** [THM-ours; EMP-ours C01e]. For CLR, every OGD displacement after task i lies in
  range(K_i) ⊂ null(X_i). Hence X_i w_T = X_i w̃_i **exactly**: OGD never changes the fitted outputs of a past task,
  whether or not task i was solved well. Sub-optimality from early stopping is frozen forever and never repaired.
  C01e: 5 iterations per task give a frozen state with mean relative residual 0.035, preserved to 8e-16.
* **Quantitative version of Prop. 9** [THM-ours; EMP-ours C01f]. Under Assumption 1, with an exact inner solve,
  e := w̃_{t-1} − ŵ_{t-1} and c_t = min L_t:

      sqrt(L_t(w̃_t)) ≤ sqrt(c_t) + ‖X_t (I − K_{t-1}K_{t-1}^T) e‖.

  Proof: the component of e inside range(K) is absorbed by a, so
  min_a ‖X_t(ŵ + K a) − y + X_t(I−KK^T)e‖ ≤ sqrt(c_t) + ‖X_t(I−KK^T)e‖ by the triangle inequality at the a that is
  optimal for ŵ.
  [EMP-ours C01f: on a task whose rows partly lie in the protected row space, the ratio of the two sides is in
  [0.90, 1.00] over 50 trials. The bound is tight.]

### 5.4 Remark 3 (projection-based deep methods) and App. D.1 (layer-wise exactness) [THM-src; assessed]

* **Remark 3**: OWM (Zeng et al. 2019), GPM (Saha et al. 2021), Adam-NSCL (Wang et al. 2021) and AdNS (Kong et al.
  2022) "are of the form (9)" for CLR and "converge approximately" to minimisers of (7). They differ in how
  K K^T is approximated and stored. In deep networks they apply (9) layer-wise.
* **App. D.1**: for f = σ₃(σ₂(σ₁(X W₁) W₂) W₃), suppose each W_j is updated by a projector onto
  ∩_{i<t} null(X_i^{(j-1)}) built from that layer's inputs on previous batches. Then
  X_i^{(0)}W₁⁺ = X_i^{(0)}W₁, X_i^{(1)}W₂⁺ = X_i^{(1)}W₂, and so on, so outputs on previous batches are unchanged.
  **This is correct in exact arithmetic, for any step size**: an induction over layers, because the protected
  activations entering layer j are themselves unchanged. A general version, with proofs, is Theorem E1 in
  `ICL_EXTENSIONS.md`.
* **Typos/imprecisions in App. D.1** [THM-ours]:
  * "Every column of X_t^{(0)} is a data sample" contradicts X_t^{(0)} W₁. With right-multiplication, **rows** are
    samples.
  * The projectors are written K^{(1)}, K^{(2)}, K^{(3)}, but defined only for j = 0, 1, 2. W_j needs K^{(j-1)}.
  * The step size of W₃ is written γ₂.
  * "the intersection ... is not empty" should be "is non-trivial (≠ {0})". An intersection of subspaces always
    contains 0.
* **Scope caveats the paper does not state** [THM-ours; EMP-ours C03]:
  * Exactness requires projecting the **final parameter displacement**, not the gradient. Adam's element-wise
    rescaling, decoupled weight decay, and a momentum buffer carried across a change of projector all leak (C03
    A4-A6: 6e-1, 6e-1, 1e-2 relative output change, versus ~1e-15 with displacement projection).
  * Biases must be inside the augmented projector (C03 A2).
  * BatchNorm in training mode breaks the per-sample assumption (C03 A8).
  * Exactness covers **only the protected samples**; see `ICL_EXTENSIONS.md` §1.
* "In reality ... the intersection might simply be empty [trivial]. A simple and effective rescue is to perform
  certain low-rank approximations" [THM-src]. Such approximations turn the exact guarantee into the bounded one of
  Thm Q2.5 (forgetting ≤ τ·displacement).

### 5.5 Example 1 (Past = Present) [THM-src; generalised; checked]

*Statement.* If G_1 and G_2 are parallel, non-intersecting affine subspaces, ICL† gives K_2 = K_1 = G_1. It is
"obsessed with the past" and ignores task 2.

*Proof.* "Parallel" means null(X_2) = null(X_1). On G_1, X_2 w = X_2 ŵ_1 is constant, so L_2 is constant on K_1. ∎

*Generalisation* [THM-ours; EMP-ours C01g]. Without Assumption 1:
* ICL† always keeps **task 1 exactly optimal**, since K_t ⊂ K_1 = G_1.
* Each task i keeps the value it had at time i.
* Task t incurs regret min_{K_{t-1}} L_t − c_t ≥ 0, which can be arbitrarily large.
* Case "skew" (ranks 4 + 7 > n = 10): zero forgetting, regret 0.84, K_2 a single point.

So ICL† without Assumption 1 is maximally stable and minimally plastic.

### 5.6 What exact ICL does *not* preserve: generalisation [THM-ours; EMP-ours C01h]

* With the minimum-norm selection rule, ŵ_t = P_{R_t} w*, where R_t is the protected row space. The total parameter
  error ‖P_{R_t^⊥} w*‖ is non-increasing, and reaches 0 when R_t = R^n.
* The **population** error of an old task, E_{x~𝒟_1}(x^T(ŵ_t − w*))², is **not monotone**. The deployed point moves
  inside null(X_1), and that changes predictions on unseen task-1 inputs.
* Task-1 population error increased at some step in 192 of 200 random streams. In the printed stream it goes
  8.64 → 10.65, 5.89 → 5.93 and 4.75 → 5.25.
* So exact ICL† gives zero **empirical** forgetting and **no guarantee on population forgetting**. Backward transfer
  in the population sense can be positive or negative.

---------------------------------------------------------------------------------------------------------------------

## 6. §3.2 Continual matrix factorisation (CMF) and App. F-G

### 6.0 Setup [THM-src]

* D_t = Y_t, whose columns span S_t ⊂ R^n. L_t((U, C); Y_t) = ‖U C − Y_t‖_F² with U^T U = I.
* Eliminating C (C = U^T Y_t) gives the PCA objective ‖U U^T Y_t − Y_t‖_F².
* G_t = {U : U^T U = I, S_t ⊂ range(U) ⊊ R^n}. The full space is excluded as trivial.
* Assumption 1 ⇔ dim Σ_t S_t < n (the data matrix [Y_1 ... Y_T] is rank-deficient). This is weaker than Peng &
  Risteski, who assume the rank r is known (and vector-valued Y_t).
* Under certain conditions this is equivalent to a two-layer linear network (C first layer, U second), citing Baldi &
  Hornik 1989 among others.

### 6.1 Implementation [THM-src; reproduced]

* Storing K_t is equivalent to storing Σ_{i≤t} S_i: any orthonormal U whose range contains the sum lies in K_t, and
  conversely.
* Maintain an orthonormal basis K_t of the sum:
  * Y_res = (I − K_{t-1}K_{t-1}^T) Y_t.
  * Ū_t = left singular vectors of Y_res with non-zero singular values.
  * K_t = [K_{t-1}, Ū_t].
* The derivation uses [K U][K U]^T Y − Y = Y_res − U U^T Y_res when K^T U = 0. We verified this identity, and the
  paper's third line drops the square on the norm, which is harmless.
* **Remark 4 (New Knowledge = New Parameters)**: rank(Y_res) is the number of new columns. If S_t ⊂ Σ_{i<t} S_i,
  nothing is added.

[EMP-ours C02, n = 50, 12-dimensional mechanism dictionary, 30 tasks with recurrences:]
* Reconstruction of every past task: 1e-15.
* Growth per task equals the Grassmann increment dim(S_t + Σ_{<t}) − dim(Σ_{<t}); recurrences add 0.
* The final span is order-invariant (5 permutations, 2e-15).
* The dual basis B_t (App. G) has n − d columns and annihilates every Y_i.
* 300 experiences drawn from 12 linear mechanisms produce exactly 12 columns.

### 6.2 Notes and corrections [THM-ours]

1. **The hypothesis space silently changes.**
   * U has a variable number of columns, so W is not a fixed subset of R^n as in §2.1.
   * C_t = U^T Y_t is **task-specific**: CMF is a "shared representation U + per-task coefficients" problem, not a
     single shared w.
   * The "expansion-based" behaviour depends on a **minimal-width selection rule**: store the smallest U in K_t. That
     rule is not part of Definition 1, since K_t also contains all wider U.
   * Expansion is bounded by the ambient n. There is no unbounded growth of the representation.
2. **App. F numerical claim needs a qualifier.** The paper says the incremental-SVD orthogonality loss of
   Brand (2006) "does not exist in our approach". The literal single-projection recipe is a classical Gram-Schmidt
   step. When late residuals approach the rank tolerance, it loses orthogonality catastrophically.
   [EMP-ours C02f′: on a Fourier-feature stream, 399 "orthonormal" columns in R^50 with |K^TK − I| = 1.0.]
   A second projection pass (CGS2) plus re-orthogonalisation of Ū_t against K gives 50 columns orthonormal to 1e-15.
3. **Remark 5 (Grow = Shrink) and App. G (dual):**
   * Store B_t, an ONB of ∩ S_i^⊥, instead. Its update is B_t = B_{t-1} · ONB(null(Y_t^T B_{t-1})). It shrinks over
     time.
   * Switching representations at dim = n/2 gives storage n·min(d, n−d). The paper says "bounded above by n·d". Ours
     is the tighter statement.
   * The information-theoretic minimum is d(n−d), the dimension of the Grassmannian (Thm Q6.1).
4. **Remark 6 (Remember = Forget).** ICL "never updates K_{t-1}". Under Assumption 1 old tasks are already optimal,
   so **empirical backward transfer is identically zero**. The paper says positive backward transfer is desirable
   "only when previous tasks are solved sub-optimally". We add that **population** backward transfer can be positive
   or negative (§5.6).
5. **Width.** The paper interprets K_t as the second layer of a two-layer linear network, so growth is "increasing
   width", and relates this to the empirical claim that wide networks forget less (Mirzadeh et al. 2022). This is an
   analogy for a linear, noise-free subspace problem, not a result about non-linear networks.

### 6.3 App. F context [THM-src]

* Oja's streaming PCA is described as a stochastic projected-gradient method that "forgets if it does not revisit past
  data ... note that we did not give a formal proof for this claim".
* Brand's incremental SVD is expansion-based and never forgets, but needs an extra QR and a larger SVD.
* Subspace tracking with a forgetting factor β is presented as a precursor of "selective/active forgetting".

---------------------------------------------------------------------------------------------------------------------

## 7. §4 Generalisation results

### 7.1 Assumption 3 (uniform convergence) [THM-src + verification note]

* Assumption: ‖w‖ ≤ B on W, and ℓ_t(·; d) is M-Lipschitz in w for every d.
* Claimed consequence, citing Shalev-Shwartz et al. (2009, Thm 5): w.p. ≥ 1−δ, for all w ∈ W,
  |L_t(w) − E ℓ_t(w)| ≤ ζ(m_t, δ) = O(M B sqrt(n log(m_t) log(n/δ)) / sqrt(m_t)).
* *Verification:* we fetched SSSS09. Its Theorem 5 assumes W ⊂ R^d bounded by B and f L-Lipschitz in w, and gives
  rate O(sqrt(L²B² d log(n) log(d/δ) / n)). The proof uses an ℓ∞ covering of W and Pollard's uniform bound. That
  bound needs the loss class to have bounded range, which the theorem statement leaves implicit [THM-ours, minor].
  ICL's Assumption 3 inherits this implicit boundedness. Without it (e.g. heavy-tailed ℓ_t(w₀; d)), the stated rate
  does not follow.
* ζ grows as sqrt(n log n): it is **vacuous for networks with n ≫ m_t**, as the paper itself says ("we need
  m_t ≫ n log n").

### 7.2 Theorem 1 (ICL† ⇒ all-task learner) [THM-src; proof reconstructed with exact constant]

*Statement.* Under Assumptions 1 and 3, for any ŵ ∈ K_T, w.p. ≥ 1−δ, for all t:
c*_t ≤ E ℓ_t(ŵ) ≤ c*_t + ζ(m_t, δ/T).

*Proof.* Apply uniform convergence at level δ/T to each task and take a union bound. Then

    E ℓ_t(ŵ) ≤ L_t(ŵ) + ζ ≤ L_t(w*_t) + ζ ≤ E ℓ_t(w*_t) + 2ζ = c*_t + 2ζ,

using L_t(ŵ) = c_t ≤ L_t(w*_t) (Prop. 1). The paper writes "c*_t + 2ζ = c*_t + ζ ... due to the big-O notation". The
**exact constant is 2ζ(m_t, δ/T)**. ∎

**Theorem G1 (scope limitation)** [THM-ours; EMP-ours C04a]. Consider noisy linear regression whose noise has a
density. Assumption 1 then holds almost surely iff the tasks' row spaces form a direct sum (Thm Q2.1); in particular
Σ_t rank(X_t) ≤ n. A small ζ requires m_t ≫ n log n, which makes generic X_t full-rank. So for T ≥ 2,
**Assumptions 1 and 3-with-small-ζ cannot hold together under noise**, and Theorem 1 is informative only for
noise-free or interpolating data.

### 7.3 Proposition 7 (approximate sufficiency) [THM-src; exact constant]

*Statement.* Under Assumptions 2 and 3, w.p. ≥ 1−δ, some w ∈ W has L_t(w) ≤ c_t + ζ(m_t, δ/T) for all t.

*Proof.* Take w* ∈ ∩ G*_t. Then L_t(w*) ≤ c*_t + ζ_t, and c*_t ≤ E ℓ_t(ŵ_t^ERM) ≤ c_t + ζ_t. **Exact: c_t + 2ζ_t.**

### 7.4 Definition 3 and Theorem 2 (relaxed continual learner†) [THM-src; corrected constants; implementability]

*Definition.* min_{W} L_t s.t. L_i ≤ c_i + ζ(m_i, δ/t), i < t.

*Theorem 2.* W.h.p. it is feasible and its minimiser w̄ satisfies E ℓ_t(w̄) ≤ c*_t + ζ(m_t, δ/T) for all t. The App. H
proof ends with "3ζ", absorbed into ζ.

*Corrected statement* [THM-ours]. Let ζ_i := ζ(m_i, δ/T) and work on the event where all T uniform deviations hold:
* Feasibility needs slack **2ζ_i** (Prop. 7 with exact constant).
* With slack s_i = 2ζ_i: every old task satisfies E ℓ_i(w̄) ≤ c_i + 3ζ_i ≤ c*_i + 4ζ_i, and the current task satisfies
  E ℓ_T(w̄) ≤ c*_T + 2ζ_T.
* The δ/t versus δ/T levels are consistent: the event at level δ/T implies the events at δ/t for t ≤ T.

*Implementability* [THM-ours]:
1. ζ involves unspecified constants and an unknown M. **As written, the slack is not computable.** For Gaussian
   linear regression the right computable slack is a χ² quantile (Thm Q2.3).
2. The constraints need every past loss L_i(·; D_i): all data, or per-task sufficient statistics. **Storage grows
   linearly in T**, unlike the exact affine case where K_t collapses to one affine subspace.
3. The constrained problem is non-convex in general. Theorem 2 concerns its *global* minimiser.

### 7.5 Theorem 3 (rehearsal ≈ ICL) and memory selection (App. B.2) [THM-src; constant; overreach]

*Statement.* Rehearsal minimises the current task's empirical loss plus, for each old task, the mean over s_t stored
samples. Its global minimiser w̄ satisfies Σ_t c*_t ≤ Σ_t E ℓ_t(w̄) ≤ Σ_t c*_t + ζ(m_T, δ/T) + Σ_{t<T} ζ(s_t, δ/T).

*Proof.* R(w̄) ≤ R(w*) ≤ Σ(c*_t + ζ_t), and Σ E ℓ_t(w̄) ≤ R(w̄) + Σ ζ_t. **Exact error: 2Σζ.** The bound controls only
the **sum** of risks; any single task can be bad.

*"Regardless of which samples we store"* [THM-src claim; THM-ours correction]:
* This holds only when the stored indices are chosen **independently of the sample contents**: uniform subsets,
  reservoir sampling.
* Content-dependent selection (loss-based, herding, "representative" samples) makes the stored set non-i.i.d., and the
  uniform-convergence step fails.
* Counterexample: store the s_t samples with the smallest loss under the current model. The stored empirical risk is
  then biased downward for every model near it.
* The paper's appeal to Araujo et al. (2022), where N. Random and Reservoir perform alike, is consistent with this
  correction: both are content-independent.

### 7.6 §4.3 constrained learning [THM-src]

* If the c*_i are application-chosen rather than minima, the ICL constraints become "constrained learning"
  (Chamon et al. 2022, Lagrangian/primal-dual algorithms and generalisation bounds). The paper calls this a
  regularisation-based reading of ICL. We did not verify Chamon et al.
* A follow-up from the same research community takes this route: Elenter et al., *Primal Dual Continual Learning*,
  arXiv:2310.00154 [PP], abstract fetched. It solves the constrained continual-learning problem with Lagrangian
  duality and uses dual variables to allocate replay memory.

### 7.7 Proposition 10 (App. E: ICL† = predictor + corrector) [THM-src; proof immediate]

*Statement.* Under Assumption 1, recursion (2) is equivalent to:
* "prediction": G_t ← argmin_W L_t (solve the task alone);
* "correction": K_t ← K_{t-1} ∩ G_t.

*Proof.* This is Prop. 1 restated. The paper presents it by analogy with Kieffer et al.'s (1998) set-membership state
estimator, K_t ← h_t^{-1}(D_t) ∩ f_{t-1}(K_{t-1}). In the ICL case the state transition f is the identity. ∎

*Our use* [THM-ours]: a non-identity f is the natural model of drifting tasks. For example, f(K) = K ⊕ B_ε inflates the
feasible set by the admissible drift before intersecting. ICL_EXTENSIONS §9 uses this for revision under change.

---------------------------------------------------------------------------------------------------------------------

## 8. Stated connections to other methods and fields (paper's claims, our assessment)

| Paper's claim | Where | Our assessment |
|---|---|---|
| ICL† never forgets (sufficiency), K_t minimal | Prop. 1, §2.2 | Sufficiency correct. Minimality correct up to O(log n) bits, exact once violation detection is required (Thm P1) |
| ICL† = bilevel optimiser = inequality-constrained = gradient-equation-constrained | Props. 2, 3 | Correct. Slater fails, so the relaxation is needed |
| ICL† = multitask learner (any positive weights) | Prop. 4 | Correct (converse inclusion needs α_i > 0) |
| ICL† = memory-based / projection method (OGD, OWM, GPM, Adam-NSCL, AdNS) | Prop. 6, Remark 3, App. C-D | Exact for CLR; error freezing (C01e). In deep nets only a sound *inner approximation* of K, and only with displacement projection (Thm E1/E3) |
| ICL† = expansion-based method; width reduces forgetting | §3.2.3 | Correct for noise-free linear subspace sums with a minimal-width rule. Noise, drift and non-linearity break "growth = intrinsic rank" (Thm Q4.2-Q4.3, C02e-g) |
| ICL = regularisation-based (constrained learning, Lagrangian) | §4.3 | Correct as a reformulation. Implementing it needs per-task losses (storage ∝ T) and computable slacks |
| Rehearsal ≈ ICL; sample selection irrelevant | Thm 3, App. B.2 | Bound correct up to a factor 2 and only in sum. Selection irrelevance only for content-independent selection |
| ICL† = predictor + corrector (set-membership estimation; Kieffer et al. 1998, Combettes 1993) | Prop. 10, App. E | Correct with static dynamics. Drift corresponds to a non-identity "prediction" map (K inflated before intersection), which the paper does not develop. We use it in ICL_EXTENSIONS §9 |
| Alternating-projection methods converge to ∩_{t≥t₀} G_t, not ∩_{t≥1} | App. E | Matches the OGD/Evron analysis; consistent with Thm P1 |
| Continual PCA dual (shrinking) representation | App. G | Correct; storage min(d, n−d)·n with switching |
| "Checking whether ∩ G_t is empty is NP-hard even for simple polytopes (Tiwary 2008)" | §2.1 | **Doubtful as stated.** For polytopes given by inequalities (H) or vertices (V), non-emptiness of the intersection is an LP feasibility problem, so polynomial: for V-polytopes, find convex weights λ^(t) with V_1λ^(1) = V_tλ^(t) for all t. Our understanding is that Tiwary's hardness concerns *computing a representation* of the intersection (e.g. V-polytopes). We could not fetch Tiwary 2008 to confirm. NP-hardness does hold for general non-convex arg-min sets. The representation-size blow-up is the relevant obstacle for ICL storage, and supports the paper's broader point [THM-ours for the LP argument] |

## 9. Limitations

### 9.1 Stated by the paper

1. ICL† is "not realizable at the current stage of research". It is an ideal (§2.2).
2. "In general, and particularly for deep continual learning, it is by no means easy to develop an *exact*
   implementation of ICL, which constitutes a major limitation" (Conclusion).
3. The generalisation theory assumes i.i.d. samples within each task. Out-of-distribution data is left to future work
   (Conclusion; App. B.2).
4. Assumption 1/2 may be strong: "in the future we would like to study how strong Assumption 1 or 2 is ... and come up
   with other alternatives" (App. D.2). Approximate common minimisers are not pursued (§2.1).
5. SVD-based implementations are only approximately ICL, because extreme singular vectors are computed iteratively
   (footnote 2).
6. The task-agnostic version (batches as tasks) inflates T and weakens the bounds (App. B.1).
7. ζ is vacuous unless m_t ≫ n log n (§4).
8. The relaxed learner is "more on the theoretical side". This text is commented out in the source, but the PMLR text
   keeps the comparison: "rehearsal is simpler to implement than the relaxed Continual Learner†".

### 9.2 Additional limitations identified here (all [THM-ours] unless tagged)

1. Under noise, Assumption 1 fails generically (Thm Q2.1). Literal ICL† is then *statistically inconsistent under
   recurrence*: repeated observations never reduce error (Thm Q2.2; C04b, constant error 0.33 versus 0.33/T for
   pooled least squares). The correct noisy analogue is RLS with confidence sets, i.e. the exact sufficient
   statistics.
2. Exactness concerns empirical losses on training samples. Predictions off the training set, and population risk,
   can change in either direction (§5.6; Thm E2).
3. For deep networks, layer-wise null-space learning is a *sound but incomplete* inner approximation of K. It can lose
   plasticity even when a shared solution exists (Thm E3; C03 G1). Function-level (Jacobian) constraints are only
   first order (C03 H1-H2: |Δf| ∝ η²).
4. Values and policies under changing rewards, and bootstrapped targets, violate Assumption 1/2 by construction
   (`ICL_EXTENSIONS.md` §8; C07).
5. Exact protection is not bit-exact in floating point. Round-off is amplified by the norms of updated downstream
   weights (C03 A1: 8.5e-14 at unit step, 8e-5 at step 1e3). Only structural isolation (untouched parameters on the
   protected path) is bit-exact (C03 E2).

## 10. Errata and gaps (summary)

| id | location | issue | severity |
|---|---|---|---|
| E1 | §2.2 minimality | Informal. Exact only for set-valued learners or with violation detection. Otherwise only up to O(log n) bits (Thm P1, C08) | clarification |
| E2 | Thm 1, Prop. 7, Thm 2, Thm 3 | Constants absorbed into O(·) ("2ζ = ζ", "3ζ"). The relaxed learner's slack ζ does not guarantee feasibility (needs 2ζ) and is not computable | minor / implementability |
| E3 | Assumption 1 vs Assumption 3 | Incompatible under noise for T ≥ 2 with generic designs (Thm G1). Thm 1 applies only to noise-free or interpolating data | significant scope limit |
| E4 | App. B.2 | "Regardless of which samples we store" holds only for content-independent selection | overstatement |
| E5 | §2.1 | NP-hardness of deciding emptiness attributed to Tiwary 2008 for polytopes; deciding is an LP (we could not verify Tiwary) | doubtful citation use |
| E6 | App. D.1 | Rows/columns convention; projector indices off by one; γ₂ for W₃; "non-empty" should be "non-trivial" | typos |
| E7 | §3.2 | Hypothesis space changes to variable-width U; per-task C; minimal-width rule not part of Def. 1 | modelling gap |
| E8 | App. F | "This numerical issue does not exist in our approach": the single-pass projection loses orthogonality near the rank tolerance (C02f′); needs re-orthogonalisation | overstatement |
| E9 | App. B.1 | Batch-level Assumption 1 is strictly stronger than task-level under noise | unstated |
| E10 | SSSS09-based ζ | Bounded-loss requirement left implicit | minor |
| E11 | Prop. 2 | Under Assumption 1 the ICL minimum at step i equals c_i; without it, separate per-task minima are needed (acknowledged only in commented-out source) | minor |

## 11. Follow-up work (abstracts fetched 2026-12-08; only abstract-level claims)

We found these via the Semantic Scholar citation graph of arXiv:2305.00316 (50 citing records returned). We fetched
the arXiv abstracts of the ones most relevant to the mathematics here:

* Peng, Elenter, Agterberg, Ribeiro, *LoRanPAC: Low-rank Random Features and Pre-trained Models for Bridging Theory
  and Practice in Continual Learning*, arXiv:2410.00645 [PR per arXiv comment "accepted to ICLR 2025"].
  * Lifts pre-trained features to a higher dimension, then solves an over-parametrised minimum-norm least-squares
    problem.
  * Finds the lifted features highly ill-conditioned.
  * **Continually truncates the SVD**, and proves small training and test errors via a recurrence relation.
  * Directly relevant to our Thm Q2.5 (truncation), and to the noise relaxation of Assumption 1.
* Nair, Eryilmaz, Liu, *PMF-CL: Pareto-Minimal-Forgetting Continual Learner for Conflicting Tasks*, arXiv:2605.19145
  [PP].
  * Reframes continual learning without a common minimiser as hindsight Pareto optimality.
  * Uses O(d²) static memory for linear/basis-function regression.
  * Claims exact hindsight Pareto guarantees for quadratic losses. Relevant to our §7 (violations).
* Elenter, NaderiAlizadeh, Javidi, Ribeiro, *Primal Dual Continual Learning*, arXiv:2310.00154 [PP]: the constrained
  (Lagrangian) route of §4.3.
* Peng & Vidal, *Mathematics of Continual Learning*, arXiv:2504.17963 [PP]: a tutorial connecting continual learning
  to adaptive filtering (RLS and related methods).
* Liu, Fu, Du, Lee, *Continual Reinforcement Learning by Planning with Online World Models*, arXiv:2507.09177
  [PR per arXiv comment "ICML 2025 Spotlight"].
  * A Follow-The-Leader shallow world model, "immune to forgetting by construction", with a regret bound.
  * Planning (MPC) handles arbitrary rewards.
  * This is the RL instantiation our Thm Q8.1 recommends.
* Peng, Tadipatri, Xu, Eaton, *Recovery Guarantees for Continual Learning of Dependent Tasks*, arXiv:2604.17578 [PP]:
  models task dependency as a non-linear transformation of previous data.
* Kim, Kim, Sohn, *Measuring Representational Shifts in Continual Learning: A Linear Transformation Perspective*,
  arXiv:2505.20970 [PP]: relevant to our Thm Q5.4 (linear migration).
* Guha & Lakshman, *On the Diminishing Returns of Width for Continual Learning*, arXiv:2403.06398 [PP]: qualifies the
  "wide networks forget less" reading of §3.2.3.
* Li, Lin, Duan, Liang, *Theory on Mixture-of-Experts in Continual Learning*, arXiv:2406.16437 [PP]: MoE in
  over-parametrised linear regression; relevant to our per-expert null-space capacity (Thm E1, C03 C1).

A dedicated literature agent should do the full citation sweep (Part 4 asks for it). This list is not exhaustive.

## 12. Reproduction status

| item | status | evidence |
|---|---|---|
| §3.1.2 CLR implementation (Prop. 5), Props. 1, 4, 8, 9, Example 1 | reproduced, plus extensions | C01: 19/19 checks |
| §3.2.2 CMF implementation, Remark 4, App. G dual | reproduced, plus numerical correction | C02: 12/12 checks |
| Thm 1-3 | analytic; constants corrected | §7 |
| App. D.1 layer-wise exactness | reproduced and generalised | C03: 31/31 checks |
