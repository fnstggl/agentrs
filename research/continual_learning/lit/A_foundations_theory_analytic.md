# LIT-A: Foundations, theory of forgetting, and exact/analytic continual learning

Team LIT-A, 2026-12-08. Scope: DIRECTIVE Part 1 §3 "Foundational mechanisms" and "Exact and analytic continual
learning", plus theory of forgetting, Bayesian, kernel and nonparametric continual learning, and §4 for RanPAC and
the official analytic-learning code.

Machine-readable index: `kb/papers_A.jsonl` (66 records, all `verified: true` for title/authors/year/venue against
a fetched source). Records whose full text could not be read say so in `evidence`/`guarantees`. Repositories:
`kb/repos_A.jsonl` (2 records). Paper ids in parentheses below refer to `kb/papers_A.jsonl`.

**Tags.** [PR] peer-reviewed statement, [PP] preprint, [THM-src] theorem read in the cited source, [THM-ours] derived
in this lab (pointer to `theory/` or `kb/claims.md`), [EMP-src] empirical claim of the source, [EMP-ours] registered
experiment of this lab, [CODE file:line@sha] read in code, [HYP] hypothesis or LIT-A reading/arithmetic not yet checked
by a registered experiment or proof.

**Coverage of the directive's named items.** All named papers were found and verified, with these caveats:
- McCloskey & Cohen 1989 and Robins 1995: metadata verified through Crossref; full text not accessible here. Their
  content is taken from French 1999, which was read. Treat it as secondary.
- McClelland, McNaughton & O'Reilly 1995: the PDF is a scan, so only the PubMed abstract was read. Same for Kumaran,
  Hassabis & McClelland 2016.
- "Order Parameters and Phase Transitions of Continual Learning in Deep Neural Networks" exists: Shan, Li &
  Sompolinsky, PNAS 123(6) e2501899123, Feb 2026; arXiv 2407.10315 (shan2026orderparams).
- Theorem statements from these sources were read from secondary sources only: Vovk 2001, Plackett 1950, and
  Koopman 1936 (Pitman-Koopman-Darmois).
- "Lin et al. 2023" is Lin, Ju, Liang & Shroff, ICML 2023.
- "Mirzadeh et al." covers two papers: NeurIPS 2020 (training regimes) and ICML 2022 (width).

---

## 1. What "forgetting" and "exactness" mean: four non-equivalent definitions

The literature uses at least four formal notions. Conflating them is the most common source of over-claiming.

1. **Criterion satisfaction.** Knoblauch et al. require θ_t to satisfy a binary criterion C (e.g. loss ≤ ε) on every
   past task: θ_t ∈ ∩_{i≤t} SAT_i (knoblauch2020optimal, Def. 5) [THM-src].
   Peng et al.'s Ideal Continual Learner keeps the set of common global minimisers K_t = ∩ argmin L_i
   (peng2023icl) [THM-src].
2. **Loss on seen tasks for the current iterate.** Evron et al. define F(k) = mean_t ||X_τ(t) w_k − y_τ(t)||²
   (evron2022linreg) [THM-src]. Lin et al. use the parameter error ||w − w*_i||², relative to its value just after
   learning task i (lin2023theory) [THM-src].
3. **Prediction drift on old inputs.** Doan et al. use ||f_T(X_S) − f_S(X_S)||² (doan2021ntkoverlap) [THM-src].
   Adam-NSCL's lemma asks for f(X_p, w_t) = f(X_p, w_p), i.e. exact output preservation on stored past training
   inputs (wang2021adamnscl) [THM-src].
4. **Joint-training equivalence.** The incremental solution equals the solution of the same objective on all data.
   This is used by ACIL's "absolute memorization" (zhuang2022acil, Thm 1) [THM-src], RanPAC's order-invariant Gram
   statistics (mcdonnell2023ranpac) [EMP-src/algebra], AFL's "invariance to data partitioning" (he2025afl) [THM-src],
   and Heckel's exact-Jacobian regulariser (heckel2022sketched) [THM-src].

These notions are not interchangeable.
- **(4) does not imply (2) or (3).** A joint ridge solution trades old-task accuracy for new-task fit whenever
  capacity is shared. ACIL reports a nonzero forgetting score (2.75% on ImageNet-1k, 5 phases) despite exact joint
  equivalence (zhuang2022acil) [EMP-src]. The lab's own counterexamples agree (C-RETG-5 [THM-ours]/[EMP-ours]).
- **(3) does not imply good learning of the new task.** See the "catastrophic anterograde interference" phase in §3.6
  (shan2026orderparams) [THM-src].
- **(1) and (2) can only both be zero if the tasks share a minimiser in the hypothesis class.** This is Peng et al.'s
  Assumption 1 and Evron et al.'s joint realisability (peng2023icl, evron2022linreg) [THM-src]. Under contradiction or
  drift, zero forgetting is the wrong objective (C-THEORY-13 [THM-ours]).

**Recommendation for CAM** [HYP]: report all four, per old task. Use joint-equivalence as the acceptance test for
analytic modules (it is checkable to numerical tolerance). Use the per-task R[t,i] matrix for retention. Never call a
joint-equivalent learner "zero-forgetting".

---

## 2. Impossibility and lower bounds: what cannot be had in general

| Result | Statement (exact assumptions) | Tag |
|---|---|---|
| Optimal CL is NP-hard (knoblauch2020optimal, Thm 1) | Optimal CL needs both: θ_t ∈ ∩ SAT_i for every task sequence in Q, and an update that depends on P_t only through SAT(P_t). If SAT_Q or SAT_∩ contains all tropical hypersurfaces or all polytopes, optimal CL is NP-hard. Proof: optimal CL decides A∩B=∅ (Lemma 2), plus Theobald 2006 / Tiwary 2008. | [THM-src] |
| Optimal CL has perfect memory (knoblauch2020optimal, Thm 2, Cor 2) | Assume storage efficiency (C_t ⊆ SAT_{1:t}), information efficiency (C_t ⊆ C_{t−1}) and finite identifiability (each equivalence set is a finite intersection of SAT sets). Then the carried information must reconstruct one point of every still-feasible equivalence class. Example: a linear model with an ε-mean-absolute-error criterion. | [THM-src] |
| Single-pass memory lower bound (chen2022memorybounds, Thm 1.1) | There is a class H of VC dimension 2d, over a universe of b-bit points, for which any (ε, 0.01)-continual learner (even improper), over k+1 realisable tasks, needs Ω(kdb/ε) bits. With c passes, (k/ε)^{2/c}·db·poly memory suffices (Thm 1.2). Proper learners need ≈ kdb/(c³ε) (Thm 1.3). | [THM-src] |
| Fixed-size exact summaries exist essentially only for exponential families (koopman1936sufficient) | Pitman-Koopman-Darmois: for i.i.d. families with parameter-independent support (plus regularity), a sufficient statistic of bounded dimension exists iff the family is exponential. | [THM-src via secondary sources; Koopman full text not read] |
| Class-incremental learning is bounded by task-ID prediction (kim2022theoretical) | CIL decomposes into within-task prediction × task-id prediction. Good WP and good TP (or OOD detection) are necessary and sufficient. | [THM-src, abstract level] |

### Caveat on the NP-hardness claim (new finding)

Tiwary 2008 (tiwary2008hardness, abstract read in the author's PDF) proves NP-hardness of *computing the facets or
vertices* of P1∩P2 when the representations are mixed, or both V. It does not prove hardness of deciding emptiness
[THM-src]. For two H-polytopes, and Knoblauch's Example 1 produces H-polytopes from data, emptiness is LP feasibility
and is weakly polynomial [HYP; standard LP theory; Tiwary's paper itself notes LP is weakly polynomial].

So the polytope branch of Knoblauch's Thm 1 supports "maintaining an explicit representation of the feasible set can
be hard". It does not support "deciding whether a new task is jointly satisfiable is hard". The tropical branch
(Theobald 2006) was not checked. This agrees with the lab's D-ICLMATH-3 and is logged as D-A-1.

The perfect-memory theorem is unaffected.

### Implications for CAM

- **No general fixed-memory, single-pass, exact continual learner exists.** This follows from the Chen et al. bound
  [THM-src] and from Fano-type counting in this lab (C-X2-12, C-THEORY-11 [THM-ours]). Bounded growth can only come
  from structure: shared mechanisms, low intrinsic dimension, exponential-family or linear-in-parameter readouts.
  It can also come from multiple passes over an archive [HYP, follows from the above].
- **Exact replay-free updating requires a quadratic loss on fixed features, or a conjugate/exponential-family model**
  (Pitman-Koopman-Darmois; jones2024bong Prop 4.1) [THM-src]. For a deep CAM network trained end-to-end, every
  replay-free method is an approximation, including EWC, online Laplace, VCL and Kalman/EKF variants (see §4).

---

## 3. Mechanism: interference geometry (what is proven, under which assumptions)

### 3.1 The linear and linearised (NTK) core

For any model that is linear in its parameters around a reference point, f(x; θ) ≈ f(x; θ0) + φ(x)ᵀ(θ − θ0) with
fixed φ, the following hold.

- **Exact forgetting formula.** Forgetting of task S is ||φ(X_S)(θ_T − θ_S)||² (doan2021ntkoverlap, Lemma 1)
  [THM-src]. For SGD with weight decay it is governed by the "NTK overlap matrices" V_Sᵀ V_k. Their singular values
  are the cosines of the principal angles between task feature subspaces (Thm 1, Cor 1) [THM-src].
- **OGD with every past Jacobian stored has exactly zero change on every stored past sample**
  (bennani2020ogdntk, Thm 2) [THM-src, preprint]. Exactness requires (i) a constant NTK and (ii) storing all past
  Jacobians. Outside the lazy regime, Jacobian constraints preserve outputs only to first order (C-THEORY-2,
  C-THEORY-4 [THM-ours]; C-B-11).
- **Regularising with the exact past Jacobian, Σ||J_A(θ − θ_A)||² with λ=1, reproduces joint training for models
  linear in θ** (heckel2022sketched) [THM-src]. Its memory is p(1 + Kn), which grows with the number of tasks.
  Sketching trades memory for approximation. A diagonal (EWC-like) approximation can forget catastrophically "even
  under otherwise ideal conditions" [THM-src].
  - LIT-A observation [HYP]: for a linear model the per-task Jacobian sum collapses to one p×p matrix Σ JᵀJ. That
    matrix is exactly the RLS statistic of §4, so "exact quadratic consolidation" and "analytic CL" are the same
    object.

### 3.2 Stateless sequential fitting in linear regression (the Evron line)

The setting: overparameterised linear regression, each task fitted to convergence from the previous iterate. The
implicit-bias update is w_t = w_{t−1} + X⁺(y − X w_{t−1}), i.e. block Kaczmarz / alternating projections. The results
need two assumptions: ||X_m|| ≤ 1 and joint realisability.

- **Two tasks.** There is no forgetting for every labelling iff every principal angle between the row spaces is 0 or
  π/2 (evron2022linreg, Thm 6) [THM-src].
- **Each task seen once.** Forgetting can be arbitrarily close to total: 1 − sup F(k) ≤ O(1/√k) (Thm 7) [THM-src].
- **Cyclic order.** T²/(24ek) ≤ sup F ≤ min{T²/√k, T²(d − r_max)/(2k)} (Thm 11) [THM-src]. Swartworth et al.
  remove the dimension dependence: O(T²/m) for m cycles (swartworth2023cyclic) [THM-src, abstract level].
- **Random order with replacement.** E F ≤ 9(d − r_avg)/k (Thm 13) [THM-src]. Improved to a dimension-free
  E F(k) ≤ 5||w*||²R²/(k−1)^{1/4}. Without replacement, randomisation alone already prevents catastrophic forgetting
  (evron2025sgd, Thms 10-11) [THM-src; preprint, ALT 2026 per arXiv].
- **Increasing ridge regularisation toward the previous iterate.** With λ_t = (13R²/3)(k+1)/(k−t+2), which needs a
  known horizon, the optimal E L(w_k) = O(1/k) is achieved (levinstein2025optimalrates, Thm 4.6, NeurIPS 2025)
  [THM-src].
- **Separable linear classification** reduces to sequential max-margin projections (POCS), with analogous bounds
  under recurrence (evron2023linclass) [THM-src, abstract level].

**What this says for CAM** [HYP]. Without stored statistics, a linear learner is safe only with task recurrence or
randomised order, and then only at polynomial rates in k. With stored statistics (§4) the same learner is exactly
joint-equivalent at every step. For any component that is linear in its trainable parameters, the second option
dominates whenever O(d²) memory is affordable.

### 3.3 Similarity, overparameterisation and order

- **Intermediate task similarity forgets most.** This is the finding of:
  - Ramasesh et al. (ramasesh2021anatomy) [EMP-src];
  - Lee, Goldt & Saxe (lee2021teacherstudent) [THM-src: teacher-student ODEs in the high-dimensional online-SGD limit];
  - Goldfarb et al. (goldfarb2024joint) [THM-src], in highly overparameterised models. Near the interpolation
    threshold, forgetting instead decreases monotonically with similarity.
- **Width and overparameterisation reduce forgetting but do not remove it at finite width.**
  - Lin et al. Thm 4.1 gives exact expected forgetting and generalisation for Gaussian features (p ≥ n+2). It tends to
    0 as p→∞ (lin2023theory) [THM-src].
  - Under-parameterised sequential least squares retains only what the last task shares: E F_T = (1/(T−1)) Σ
    ||w*_T − w*_i||² (Thm 4.3) [THM-src].
  - Empirically, MLP width 32→2048 cuts forgetting substantially and depth does not help (mirzadeh2022wide)
    [EMP-src].
- **Second-order view.** F ≈ ½ Δwᵀ H Δw ≤ ½ λ_max ||Δw||², a local Taylor bound (mirzadeh2020regimes) [THM-src,
  approximate]. A well-tuned "stable SGD" regime is a baseline CAM must beat [EMP-src].
- **Deeper layers carry most of the forgetting** (ramasesh2021anatomy) [EMP-src]. This supports the
  "frozen/slow encoder + fast exact head" cut [HYP].
- **Task order matters for stateless learners.**
  - Lin et al. give a special case in which the most dissimilar task should come first (lin2023theory) [THM-src].
  - Li & Hiratani: go from least representative to most typical, with adjacent tasks dissimilar (li2025taskorder)
    [THM-src, abstract level].
  - Analytic learners with order-invariant statistics remove this dependence entirely (zhuang2022acil,
    mcdonnell2023ranpac) [THM-src/algebra].
- **Re-learning the same target sequentially with unbalanced sample sizes degrades generalisation** in NTK ridgeless
  regression ("self-knowledge forgetting"; karakida2022curves) [THM-src, abstract level]. Accumulating sufficient
  statistics, rather than refitting sequentially, avoids this by construction [HYP].

### 3.4 Order parameters and phase transitions (Shan, Li & Sompolinsky, PNAS 2026)

The theory treats each task as Gibbs sampling of the weights under E = squared error + L2 + λ||Θ_t − Θ_{t−1}||²,
with β→∞, in deep wide ReLU networks (shan2026orderparams) [THM-src].

**Single head.**
- The theory is exact for N→∞ with α = P/N → 0.
- Short-term forgetting is ≈ 2(γ_RF − γ_rule): relevant-feature similarity minus rule similarity [THM-src].
- Depth lowers short-term forgetting but lengthens the time constant of long-term forgetting [EMP-src].

**Multi-head** (task-specific readouts; penalty on hidden weights only; P, N→∞, α = O(1), T = 2, L = 1). There are
three phases [THM-src]:
- **Fixed representation (α < 1):** F = 0.
- **"Overfitting" (1 < α < α_c ≈ γ_sim^{-2}):** F = 0. This is because representation changes stay in the null space
  of the old readout a_1. But new-task generalisation diverges: **catastrophic anterograde interference**.
- **Generalisation (α > α_c):** partial forgetting with finite new-task error.

**Why this matters for CAM** [HYP]. Exact null-space protection of old readouts (Adam-NSCL/GPM/OWM style, §6) can put
a network precisely in the "zero forgetting, no generalisation" phase. Every protected-update experiment must
therefore report new-task held-out generalisation and fresh-learner-relative adaptation (DIRECTIVE §17), not just
retention.

---

## 4. Mechanism: sufficient statistics and exact incremental solutions

### 4.1 The algebra (RLS / online ridge / FTL on square loss)

Take a fixed feature map z = φ(x) and square loss.

**Statistics.**
- A_t = λI + Σ_{i≤t} z_i z_iᵀ (d×d) and B_t = Σ z_i y_iᵀ (d×C) are additive over samples.
- W_t = A_t⁻¹ B_t is exactly the joint ridge solution on all data seen so far.

**Exact properties.** These follow from the algebra and from Plackett 1950 (plackett1950rls, content not read;
standard results restated in orabona2019modern and in RLS/ACIL derivations) [THM-src]:
- **Order invariance.**
- **Shard mergeability.** Statistics from independent runs or clients sum exactly (he2025afl, "absolute aggregation")
  [THM-src].
- **Exact unlearning by subtraction**, in exact arithmetic only. In floating point, downdating amplifies error
  (C-THEORY-10 [THM-ours]).
- **Rank-n Woodbury recursion** for A_t⁻¹: R_k = R_{k−1} − R_{k−1}Xᵀ(I + X R_{k−1} Xᵀ)⁻¹X R_{k−1}
  (zhuang2022acil, Eq. 10) [THM-src].

**Regret, from the helper reading of the sources.**
- **Vovk-Azoury-Warmuth (VAW) forecaster.** This is FTRL that also includes the current input's ½⟨z_t, w⟩² in the
  regulariser, i.e. it "hallucinates" label 0 for the current input. Its regret is
  ≤ (λ/2)||u||² + (dY²/2) ln(1 + R²T/(λd)) for all u (orabona2019modern Thm 7.44) [THM-src].
  - It assumes ||z_t|| ≤ R and |y_t| ≤ Y, but the algorithm does not need to know Y (vovk1997aar) [THM-src].
  - The constant d is optimal: there is a lower bound of (d − ε)Y² ln T − C (vovk1997aar Thm 2) [THM-src].
- **Plain online ridge, i.e. FTL on the regularised past losses.** Its bound is about 4× worse and needs predictions
  bounded or clipped by a known Y (azoury2001relative Thm 4.6) [THM-src]. Ridge can suffer L_T = 4T + o(T) where the
  VAW comparator bound is T + O(1) (vovk1997aar Thm 3) [THM-src].
- **FTL in general.**
  - It is O(log T) for strongly convex or exp-concave losses on bounded domains (hazan2007logregret;
    orabona2019modern Cor 7.25) [THM-src].
  - It fails with Ω(T) regret on linear losses (orabona2019modern Ex 2.10; hazan2016ocobook §5.1) [THM-src].
  - FTRL/OGD give O(GD√T) for convex Lipschitz losses, which is tight (zinkevich2003oco; hazan2016ocobook Thms
    3.1, 5.2) [THM-src].

**What this buys CAM** [HYP].
- **Regret vs. forgetting.** Regret bounds are about online prediction quality, not about forgetting. The relevant
  guarantee for retention is the joint-equivalence identity, not the regret bound. An FTL learner has zero
  "forgetting relative to the joint objective" by definition, yet its per-task loss on old tasks can still rise when
  new data conflict (§1).
- **Losses.** FTL is the right rule for strongly convex losses such as square loss on world-model regression and
  reward regression. It is the wrong rule for linear or bandit-type losses, e.g. a policy trained on raw advantages
  without curvature.

### 4.2 Bayesian views: exact only for linear-Gaussian or conjugate models

The following come from the helper's reading of the sources; details are in the records.

**Kalman filter.** It is exact Bayesian filtering for a linear-Gaussian state-space model. With no drift (γ = 1) it is
exactly Bayesian linear regression, with posterior mean equal to the ridge solution, at O(m²) per step. RLS is this
static-state filter (titsias2024kalmanocl, App. A) [THM-src].
- An RLS forgetting factor equals a larger natural-gradient learning rate (ollivier2018ngkalman, Prop. 3) [THM-src].
- Titsias et al. filter only the linear readout. They add a variance-preserving drift
  w_n ~ N(γ_n w_{n−1}, (1 − γ_n²)σ_w² I) with γ_n learned online. The backbone is trained by SGD. Classification uses
  a Gaussian surrogate likelihood, which is approximate [THM-src/EMP-src].
- Replay-free filtering matched online SGD with replay on CLOC (titsias2024kalmanocl) [EMP-src].

**Extended Kalman filter and natural gradient.**
- The EKF on static parameters with an exponential-family likelihood is algebraically identical to online natural
  gradient with learning rate 1/(t+1) (ollivier2018ngkalman, Thm 2) [THM-src]. It is approximate Bayes when the model
  is nonlinear.
- LoFi: the low-rank EKF update "cannot be computed exactly"; it linearises, does a conjugate update, and then
  projects to rank L (chang2023lofi) [THM-src].
- One unit-learning-rate natural-gradient step equals exact Bayes only for a conjugate exponential-family pair
  (jones2024bong, Prop. 4.1) [THM-src].

**Laplace and EWC.** Laplace is exact only asymptotically. The correct online recursion keeps ONE quadratic penalty
anchored at the latest MAP, with precision Λ_{t+1} = H_{t+1}(μ_{t+1}) + Λ_t (ritter2018kfaclaplace, Eqs. 5-7; Huszár
PNAS 2018) [THM-src/PR]. EWC's per-task penalties double-count early tasks (huszar2018ewcnote) [PR].

**Variational and related.**
- VCL is exact iff the true posterior stays in the variational family (nguyen2018vcl) [THM-src].
- Single-head split MNIST failures and coreset-dominated performance are reported in a workshop paper
  (farquhar2019unifying) [EMP-src, workshop].
- BGD is mean-field and approximate (zeno2018bgd) [PP].

**Implication** [HYP]. A Bayesian treatment adds two things to the analytic head at no change in exactness:
calibrated predictive uncertainty (DIRECTIVE §6 "uncertainty estimation") and a principled drift or forgetting
parameter for genuinely non-stationary mechanisms. The trigger should be estimated, e.g. via a conflict statistic
(C-ICLMATH-12 [THM-ours]) or a learned γ (Titsias). It should not be fixed.

### 4.3 Kernel and nonparametric online learning (exactness versus growth)

- **Kernel RLS with ALD sparsification.** A point is admitted iff its novelty δ = k(x,x) − k̃ᵀK̃⁻¹k̃ > ν
  (engel2004krls) [THM-src].
  - The dictionary is finite for a continuous Mercer kernel on a compact set (Thm 2.1).
  - The dictionary size is N ≤ Cν^{−d} for a Lipschitz kernel on X ⊂ ℝ^d (Prop. 2.2), i.e. exponential in input
    dimension.
  - Memory and time are O(m²) per step.
  - The approximation error is controlled by ν (Prop. 2.3: ||K − AK̃Aᵀ|| ≤ tν offline) [THM-src, tech-report
    version].
- **Sparse online Gaussian processes (Csató-Opper).** They use a KL projection (ADF). This is exact for a Gaussian
  likelihood if all points are kept; budgeted deletion is approximate and order-dependent (csato2002sogp) [PR].
  Streaming sparse GPs recover batch Power-EP when hyperparameters and pseudo-inputs are fixed, and the exact
  posterior with a pseudo-point at every input (bui2017streamingsgp) [PR].
- **Random Fourier features.** sup-error ≤ ε over a compact M with D = Ω((d/ε²) log(σ_p·diam M/ε)) features
  (rahimi2007rff, Claim 1) [THM-src]. This is the theoretical basis for the RanPAC / ACIL / Losse random expansions.
- **Kernel Continual Learning.** Per-task kernel ridge classifiers on stored coresets, with variational random
  Fourier features. It requires task identity at test and grows per task (derakhshani2021kernelcl) [PR].

**Implication** [HYP]. Nonparametric learners are exact or near-exact only by growing: dictionary size scales like
ν^{−d}. In a fixed random-feature space they are exact but capacity-limited. This is the same exactness–growth
trade-off as Chen et al.'s lower bound. The kernel view says where to grow: where the novelty δ is large. That is a
principled expansion trigger for Architecture D.

---

## 5. Mechanism: analytic continual learning on frozen features (ACIL family, RanPAC, OA)

### 5.1 What the methods are

All of these share one template [THM-src/CODE]:

1. Obtain a feature extractor by backprop, or take a pre-trained one. Adapt it at most on the first task or session,
   then **freeze** it.
2. Apply a fixed random expansion: ReLU(fW), Gaussian kernel or sparse binning.
3. Keep ridge statistics, or the inverse autocorrelation R = A⁻¹.
4. Recompute or recursively update the closed-form head.

| Method | Feature adaptation | Expansion | Statistic kept | Exactness claim |
|---|---|---|---|---|
| ACIL (zhuang2022acil) NeurIPS'22 | backprop on base half of classes, then frozen | ReLU random, d_fe = 8192 | R (d_fe²) | Thm 1: = joint ridge [THM-src] |
| G-ACIL/GACL (zhuang2024gacl) NeurIPS'24 | frozen | same | R | joint-equivalent for mixed/imbalanced phases [THM-src] |
| GKEAL (zhuang2023gkeal) CVPR'23 | frozen | Gaussian kernel, centres from base data | R | head exact given centres [CODE] |
| DS-AL (zhuang2024dsal) AAAI'24 | frozen | two activations | two R matrices | main stream exact; compensation stream not proven (see 5.3) |
| AIR (fang2024air) preprint | frozen | ReLU random | per-class A_c (C·d²) | exact for class-reweighted ridge [THM-src] |
| F-OAL (zhuang2024foal) NeurIPS'24 | frozen pre-trained, feature fusion | — | RLS | online RLS head [PR, abstract] |
| AFL (he2025afl) CVPR'25 | frozen pre-trained | — | per-client statistics | partition-invariant aggregation [THM-src] |
| RanPAC (mcdonnell2023ranpac) NeurIPS'23 | PETL trained on task 1 only, then frozen | ReLU random, M = 10⁴ | G (M²), C | order-invariant G, C; λ re-chosen per task [EMP-src/algebra] |
| LoRanPAC (peng2025loranpac) ICLR'25 | frozen pre-trained | random features | truncated SVD | not exact; bounded train/test error (Thms 1-2) [THM-src] |
| FSA (panos2023fsa) ICCV'23 | first session only | — | LDA means + shared covariance | — [PR] |
| Losse-FTL / OA (liu2024losse, liu2025onlinewm) ICLR'24 / ICML'25 | none (fixed random) | sparse soft binning, D large | A (D²), B | dense solve = joint ridge; sparse rule = block-coordinate FTL (approximate) [THM-src] |

### 5.2 Where exactness holds, and where it silently depends on a frozen feature extractor

Exactness is conditional on four things. Each is an assumption, not a property of the method.

- **The features z = φ(x) are a deterministic function that never changes.**
  - What is frozen:
    - ACIL freezes the CNN after base training (zhuang2022acil §III) [THM-src].
    - RanPAC freezes after first-session PETL (mcdonnell2023ranpac, Alg. 1) [THM-src].
    - OA never trains its encoder (liu2025onlinewm) [THM-src].
  - The authors acknowledge the cost. ACIL "extracts the feature of new task classes using a somewhat obsolete
    feature extractor" [PR]. RanPAC: "if a new dataset drifts considerably … the benefits of PETL may be reduced"
    [PR].
  - Consequence: if φ changes, stored statistics refer to features that no longer exist. Joint-equivalence is then
    to a counterfactual dataset. Zero-padding new features is exact only if the new feature vanished on every past
    input (C-THEORY-14, C-X2-2 [THM-ours]). Old statistics cannot backfill new nonlinear features
    (C-ICLMATH-11 [THM-ours]).
  - This is the central obstacle for DIRECTIVE Architecture D.
- **Every quantity that enters the solve must be fixed in advance.**
  - Choosing λ per task from the current task's split (mcdonnell2023ranpac App. C.1;
    [CODE RanPAC.py:138-150@cf4b301]) makes the final head depend on stream order through λ.
  - Re-weighting classes after the fact needs finer statistics: AIR stores one d×d matrix per class
    [CODE analytic/AnalyticLinear.py:131-211@0afd6bf].
  - Residual / compensation targets computed from a changing head break order invariance (5.3).
  - General rule [HYP]: the granularity of the stored statistics fixes, once and for all, which future objectives
    remain exactly solvable.
- **The comparator is ridge on frozen features, not joint training of the whole network.**
  - In RanPAC's tables "Joint" means SGD on all data with cross-entropy, which is a different model
    (mcdonnell2023ranpac §5) [PR].
  - RanPAC beats the jointly trained linear probe on all seven CIL datasets [EMP-src]. That is a statement about
    representation quality, not about continual learning.
- **Arithmetic.** See 5.4.

### 5.3 Code-level findings (kb/repos_A.jsonl)

**ZHUANGHP/Analytic-continual-learning @0afd6bf (MIT).**

- **Core update** [CODE analytic/AnalyticLinear.py:100-128@0afd6bf]:
  - `R = I/γ`
  - `K = inverse(I + X R Xᵀ)`
  - `R -= R Xᵀ K X R`
  - `W += R Xᵀ (Y − X W)`
  - New class columns of W are zero-padded, and labels of absent classes are zero.

  This is the mini-batch RLS form. It is algebraically equal to ACIL Eqs. 9-10, including class-incremental padding.
  Zero-initialised columns are exactly the joint solution for labels that were zero on all past data.
- **Numerics of that update.**
  - It uses the covariance (inverse) form with an explicit `torch.inverse` and no re-symmetrisation; float64 is the
    default. The repo itself warns that small γ causes instability.
  - An unregistered LIT-A scratch check used synthetic ReLU random features, d = 1024, N = 12,800, γ = 0.1,
    cond ≈ 2·10⁵. Relative error to batch ridge was:

    | Method | float64 | float32 |
    |---|---|---|
    | This RLS update | 1·10⁻¹¹ | 4·10⁻³ (R asymmetry 5·10⁻⁴) |
    | Accumulating A = Σzzᵀ then solving | — | 7·10⁻⁴ |

    [HYP: must be re-run as a registered experiment before citation]. This is consistent with C-THEORY-9
    [THM-ours/EMP-ours].
- **Test-split model selection in base training** [CODE analytic/ACIL.py:181-188, main.py:121-141@0afd6bf].
  - The "best" base-training checkpoint is chosen by phase-0 TEST accuracy and saved as `backbone.pth`.
  - The same run continues with the last-epoch weights. Runs that reload `backbone.pth` inherit a test-selected
    backbone.
- **DS-AL compensation stream** [CODE analytic/DSAL.py:61-78@0afd6bf].
  - It fits residuals `Y − main(X)` computed with the main stream as updated so far, with old-class columns zeroed
    (PLC).
  - Since the residual targets depend on the main stream's state at each phase, the overall model is not provably
    joint- or phase-invariant. Only the main stream is (Thm 1).
  - The paper says it has "theoretically demonstrated … a phase-invariant property" and supports it empirically up to
    500 phases (zhuang2024dsal) [EMP-src]. The proof covers only the main stream [HYP: logged as D-A-2].
- **AIR memory.** AIR stores C·d² (per-class autocorrelations): O(C d²) memory
  [CODE analytic/AnalyticLinear.py:131-211@0afd6bf].
- **GKEAL centre selection** [CODE analytic/Buffer.py:93@0afd6bf]. `randperm(size)` picks kernel centres from the
  first `size` samples instead of uniformly from all base data. This is minor.
- **Pretrained weights.** torchvision backbones on non-ImageNet datasets load ImageNet-pretrained weights even when
  base training is done [CODE main.py:98-99; models/__init__.py:106-107@0afd6bf]. CIFAR ResNet-32 is unaffected.

**McDonnell-Research-Lab/RanPAC @cf4b301 (MIT).**

- Faithful to the paper's Algorithm 1 and Appendix C.1 [CODE RanPAC.py:91-150, 246-260@cf4b301]:
  - G and Q are float32 CPU accumulators (`torch.zeros` default dtype).
  - The head is `torch.linalg.solve(G + λI, Q)`, which is LU, not Cholesky.
  - λ is swept over 10^{−8..8} on an 80:20 split of the current task only.
- No test-set model selection was found; the first session keeps the final epoch.
- The code is GPU-only as written (`.cuda()` hard-coded). It was not run here.

**Online-world-model code (OA).** LIT-C found that sail-sg/ContinualBench contains only the environment, not the
agent (C-LITC-5). The analytic world-model agent therefore has to be re-implemented from the paper (liu2025onlinewm
Eqs. 3-4) [CODE per LIT-C].

### 5.4 Memory and compute: the O(d²) cost is real and determines the design

**Storage of A or R** [HYP: arithmetic]:
- Size is d² numbers. A symmetric matrix needs d(d+1)/2; R from Woodbury is stored dense.
- d = 1,024 → 8.4 MB in float64.
- d = 8,192 (ACIL default) → 537 MB in float64.
- d = 10,000 (RanPAC) → 800 MB in float64, or 400 MB in float32 as in the code.
- d = 16,384 (ACIL on ImageNet) → 2.1 GB.
- d = 24,300 (OA) → about 4.7 GB in float64 (C-LITC-4).
- d = 65,536 → 34 GB.
- B adds d·C.
- AIR multiplies the storage by the number of classes.

**Compute** [HYP: arithmetic]:
- A rank-1 update costs O(d²) flops (≈ 2·10⁸ at d = 8,192).
- A rank-n batch update costs O(n d² + n² d + n³).
- A fresh Cholesky solve costs ≈ d³/3 (≈ 1.8·10¹¹ at d = 8,192).
- OA's sparse rule reduces each step to a K×K solve on the active set, but gives up exactness (C-LITC-1).

**Compared with keeping raw data** [HYP: arithmetic; decision-relevant]:
- Storing N raw inputs of dimension p costs N·p numbers. A costs about d²/2.
- When features are expanded far beyond the input dimension (d ≫ p, e.g. p = 64 state-action inputs and d = 8,192
  features), the raw experience archive is smaller than A until N ≈ d²/(2p) ≈ 5·10⁵ transitions.
- The archive also allows exact backfilling when φ changes. A does not.
- **For CAM-scale experience streams (10³–10⁶ transitions), an append-only raw archive plus periodic exact refits
  can be cheaper and strictly more flexible than storing the d×d statistic.**
- The d×d statistic wins only for very long streams, or where raw data may not be kept (privacy or retention
  policy).

### 5.5 Numerical exactness is not algebraic exactness

**Ill-conditioning.**
- LoRanPAC shows that accumulated random-feature Gram matrices become highly ill-conditioned as tasks accumulate.
  The smallest singular values collapse while the largest stay put (peng2025loranpac, Fig. 1) [EMP-src].
- This causes training-loss increases and accuracy drops for min-norm solves. It also makes RanPAC unstable with
  respect to λ and in one-class-per-task streams [EMP-src].
- Their fix, continual SVD truncation, is stable with error bounds, but it is not joint-equivalent [THM-src].

**Floating point.** Lab results show:
- thread-count-dependent bits (C-RETG-11 [EMP-ours]);
- batch-composition-dependent bits (C-RETG-10 [EMP-ours]);
- P-form RLS error governed by P_0 = I/λ (C-THEORY-9 [THM-ours]).

**Acceptance test for Architecture A** [HYP]:
- Compare against a float64 batch ridge, reporting relative error, prediction differences, cond(A) and λ.
- Accumulate A in float64 with Kahan or pairwise summation, or use a square-root (Cholesky / QR) form.
- Re-solve rather than keep a drifting R.
- Report tolerance-level, not bitwise, equivalence unless determinism is engineered (C-RETG-12).

---

## 6. Mechanism: exact and approximate null-space-constrained learning

- **OWM is literally the RLS inverse-correlation matrix used as a projector.** The projector is
  P = I − A(AᵀA + αI)⁻¹Aᵀ, updated by the RLS gain k = P x̄/(α + x̄ᵀP x̄), with weight change ΔW = κ P ΔW_BP
  (zeng2019owm) [THM-src]. With α > 0 it is a soft projector. Performance loss tracks projector rank depletion
  [EMP-src].
  - [HYP] The same O(d²) statistic therefore gives either an exact ridge head (analytic CL), or a protected-subspace
    projector for shared layers (OWM), or both.
- **Adam-NSCL.** If each layer's update lies in the exact null space of that layer's past inputs, computed at each
  past task's own parameters, outputs on all past training inputs are preserved exactly (wang2021adamnscl, Lemma 2,
  Cor. 1) [THM-src]. The uncentred covariance (h_l² memory) has the same null space (Condition 1) [THM-src].
  The practical method departs from the lemma in three ways:
  - it uses an approximate null space (singular values ≤ a·λ_min);
  - it regularises BatchNorm with EWC instead of projecting it;
  - it is evaluated multi-head with task identity at test.

  So preservation is approximate [THM-src/PR]. It projects the final Adam step, which is the correct object
  (C-B-8, C-THEORY-7, C-RETG-3).
- **What null-space methods guarantee, and where exactness stops.**
  - For networks of linear layers with fixed nonlinearities and frozen normalisation, the final displacement is
    projected and the bases are complete (C-THEORY-5, C-ICLMATH-4 [THM-ours]; C-B-6). Then exactness holds on the
    protected (spanned) inputs only, not off them (C-ICLMATH-5).
  - In smooth nonlinear networks it is first-order only (C-THEORY-2/4 [THM-ours]; bennani2020ogdntk).
- **Saturation and anterograde interference.** The protected subspace grows monotonically, so plasticity must fall
  (Adam-NSCL's a trade-off; OWM rank depletion) [EMP-src].
  - Shan et al. show that zero forgetting via null-space confinement can coexist with diverging new-task error
    (shan2026orderparams) [THM-src].
  - [HYP] Null-space methods need an explicit capacity monitor and an expansion trigger, as the directive's
    "allocate new capacity rather than silently destroying old knowledge" asks.

---

## 7. Mechanism: complementary learning systems and classical connectionism

- **Shared distributed weights trained only on new items overwrite old mappings within a few updates.**
  - McCloskey & Cohen's ones/twos addition: 100% → 20% after one trial of the new set, 0% after 15 (via French 1999)
    [EMP-src, secondary].
  - Ratcliff: forgetting plus degraded old/new discrimination that no tested variant fixed (ratcliff1990recognition)
    [EMP-src].
- **French's diagnosis** (french1999catastrophic) [PR]:
  - The cause is representational overlap, the same property that yields generalisation.
  - Overlap reduction (sparse or orthogonal codes) costs generalisation and discrimination.
  - Rehearsal of any old subset helps.
  - Robins' pseudorehearsal (random probes of the old network) approximates the old function without data
    (robins1995pseudorehearsal, content via French) [EMP-src, secondary].
- **Complementary learning systems** (mcclelland1995cls; kumaran2016clsupdated) [PR, abstracts]:
  - Slow interleaved learning in a structured store, plus a fast episodic store that replays.
  - The update adds goal-weighted replay, and fast neocortical learning when information is consistent with an
    existing schema.

**Mapping to CAM** [HYP]. The exact analytic head plus an append-only episodic archive is a mathematically clean
version of the fast system. The archive serves exact backfill and refits. The statistic serves O(1)-in-N updates.

The slow system is a representation-learning component consolidated by interleaved replay from the archive. That is
exactly where §5.2's frozen-φ assumption must be broken deliberately, and where no exactness theorem from this
literature applies.

Schema-consistent fast learning has a testable analogue: a conflict statistic computed from the stored statistics
gates whether new data may be merged into a shared mechanism (C-ICLMATH-12 [THM-ours]).

---

## 8. Task-identity assumptions in the reviewed methods

| Needs task id at test | Boundaries only | Task-free |
|---|---|---|
| Adam-NSCL (multi-head experiments) | Evron line, Lin, Doan/Bennani (multi-head experiments), Knoblauch, Peng ICL, Heckel, Levinstein | ACIL/GACL/GKEAL/DS-AL/AIR/F-OAL (single head, label-supervised; GACL explicitly handles mixed phases) |
| Kernel CL (Derakhshani) | VCL (multi-head head creation), Ritter, Huszár | RanPAC (boundaries only to re-select λ) |
| OWM CDP module (context signal) | Mirzadeh 2020 (multi-head benchmarks) | Titsias Kalman, LoFi, BONG, BGD |
| Shan et al. multi-head phase analysis | | Losse/OA world model (the planner is given each task's reward; C-LITC-15) |

Exact analytic heads are naturally task-free, because the statistics make no reference to tasks. Null-space and
projection methods need boundaries to decide when to add a subspace, and the reviewed experiments also give task
identity at test [PR/THM-src].

---

## 9. Concrete implications for CAM

All of these are [HYP] unless tagged otherwise.

1. **Use exact analytic components wherever the loss is quadratic in the trainable parameters on fixed features.**
   Candidates: one-step dynamics s′ − s, reward, outcome and skill-applicability regression, value regression with
   fixed targets.
   - Accept them only if batch-ridge equivalence holds to a stated tolerance in float64 (§5.5).
   - Bootstrapped value targets are excluded: their targets move, so FTL equivalence is to a moving objective
     (C-AUD1-10, C-ICLMATH-13).
2. **Treat "frozen φ" as an explicit, versioned dependency.**
   - A head's statistics are bound to a φ version.
   - Changing φ requires one of: exact backfill from the archive, a new independent head and statistics with the old
     ones kept immutable, or a declared approximation.
   - Zero-padding is exact only for features that vanish on all past inputs (C-THEORY-14).
3. **Keep an append-only raw experience archive.** It is cheaper than A for realistic CAM stream lengths when d ≫ p
   (§5.4). It enables backfill, refits under a new φ, multi-pass consolidation (Chen et al. Thm 1.2), and randomised
   replay order (Evron 2025).
4. **Choose the statistic granularity deliberately.**
   - Global A cannot be re-weighted per class, task or mechanism later.
   - Per-mechanism or per-block statistics (block-diagonal or sparse feature supports) give both sub-quadratic memory
     and exact retention under disjoint supports (C-RETG-6, C-ICLMATH-16).
5. **Report joint-equivalence and per-task retention separately.** Expect joint-equivalent learners to lose accuracy
   on old tasks under capacity sharing (C-RETG-5; ACIL F = 2.75%).
6. **For shared neural layers, use null-space projection of the final optimiser displacement**, with:
   - normalisation layers included;
   - a capacity (projector-rank) monitor;
   - held-out new-task generalisation tracked, because of the Shan et al. anterograde-interference phase.

   Expand capacity when the free subspace is exhausted.
7. **Strong baselines.** Use RanPAC- or FSA-style "adapt once, accumulate second-order statistics", and a well-tuned
   stable-SGD regime. Both beat many dedicated CL methods (mcdonnell2023ranpac, panos2023fsa, mirzadeh2020regimes)
   [EMP-src].
8. **Use a Bayesian head (Kalman or RLS with an estimated drift) only where mechanisms are genuinely non-stationary.**
   Estimate the drift (Titsias γ, or a conflict test). Do not use a fixed forgetting factor, which silently converts
   exact retention into exponential forgetting.

---

## 10. The 10 most decision-relevant findings for the architecture search

1. **Exactness in analytic CL always means equivalence to ridge on frozen features.** It never covers representation
   learning, and it is not zero forgetting of old-task accuracy.
   - Evidence: ACIL Thm 1 and its reported F > 0; RanPAC first-session freezing; OA's fixed encoder
     (zhuang2022acil, mcdonnell2023ranpac, liu2025onlinewm) [THM-src/EMP-src]; C-RETG-5 [THM-ours].
2. **General single-pass continual learning with sublinear memory is impossible**, even improperly: Ω(kdb/ε) bits
   (chen2022memorybounds) [THM-src]. Exact fixed-size summaries exist essentially only for exponential-family or
   conjugate models (Pitman-Koopman-Darmois; jones2024bong) [THM-src]. Bounded growth must come from structure or
   from revisiting an archive.
3. **Knoblauch's NP-hardness via polytopes concerns computing representations of the intersection, not deciding
   feasibility** (tiwary2008hardness) [THM-src; D-A-1]. Feasibility checks for new data against stored linear
   constraints remain tractable. The perfect-memory result stands.
4. **In linear and NTK models, forgetting is determined by principal angles between task feature subspaces.** It is
   exactly zero only for orthogonal or identical subspaces (doan2021ntkoverlap, evron2022linreg Thm 6) [THM-src].
   Without stored statistics, forgetting vanishes only with recurrence or random order, at rates
   k^{−1/4}…k^{−1} (evron2025sgd, levinstein2025optimalrates) [THM-src]. With an O(d²) statistic it is exact
   immediately.
5. **Zero forgetting via null-space confinement can coexist with catastrophic failure to generalise new tasks**
   ("catastrophic anterograde interference"; shan2026orderparams) [THM-src]. Protected-update architectures must be
   evaluated on new-task held-out generalisation.
6. **The O(d²) statistic is large:** 537 MB at d = 8,192 and 4.7 GB at d = 24,300 in float64. **A raw archive of
   low-dimensional inputs is smaller until about d²/(2p) samples** and allows exact backfill [HYP: arithmetic].
   Store raw experience; treat statistics as a cache.
7. **Numerical non-exactness is the practical failure mode of exact methods.**
   - Ill-conditioned random-feature Gram matrices (peng2025loranpac) [EMP-src].
   - Float32 covariance-form RLS: about 4·10⁻³ relative error in an unregistered LIT-A check vs 1·10⁻¹¹ in float64
     [HYP].
   - Use float64 accumulation with a Cholesky or square-root solve, and tolerance-based acceptance.
8. **Statistic granularity fixes which objectives stay exactly solvable.** Examples: per-task λ selection (RanPAC),
   class re-weighting needing per-class d² matrices (AIR), residual streams breaking order invariance (DS-AL)
   [CODE/THM-src; D-A-2].
9. **For square loss, VAW achieves (dY²/2) ln(1 + TR²/(λd)) regret with the optimal constant d and without
   bounded predictions. Plain online ridge (FTL) gets O(d log T) only with predictions bounded or clipped by a known Y,
   and is otherwise beaten. FTL fails on linear losses** (orabona2019modern, vovk1997aar, azoury2001relative)
   [THM-src]. Exact analytic learning fits world-model and reward regression, not raw policy-gradient objectives.
10. **Kernel and nonparametric learners are exact only by growing.** KRLS dictionary size is ≤ Cν^{−d}
    (engel2004krls) [THM-src]. Their novelty statistic δ = k(x,x) − k̃ᵀK̃⁻¹k̃ is the same quantity an analytic CAM
    learner can compute from A to decide when to expand features or allocate a new mechanism [HYP].

---

## 11. Open questions (also appended to kb/open_questions.md)

1. Can a growing φ be versioned so that each head's statistics stay exact, while a combined predictor's error versus
   true joint training on [φ_old, φ_new] is provably bounded without full backfill? What is the minimal archive
   subsample (cf. Q-ICLMATH-5)?
2. Is there a VAW-style ("hallucinated current input") variant for CAM's multi-output world model, and does its
   better constant matter at CAM horizons? Online ridge needs bounded predictions or clipping.
3. How fast do CAM's random-feature or learned-feature Gram matrices become ill-conditioned over 10³–10⁴ task
   shifts? Does truncation (LoRanPAC) or ridge (ACIL) degrade retention more?
4. Is Theobald 2006's tropical-hypersurface result a hardness result for deciding emptiness? If so, the
   NP-hardness of Knoblauch Thm 1 survives through that branch. Not fetched.
5. For OA's sparse block-coordinate FTL, how large is the lag to the dense joint solution on CAM streams, and does it
   cause measurable forgetting under task shifts? Assumption A1 of its regret theorem is violated by first visits
   (C-LITC-2).
6. Where on the Shan et al. phase diagram (α = P/N, γ_sim) do CAM's protected-update experiments sit? Can α be
   measured from CAM's representation and dataset sizes to predict anterograde interference before training?
7. Does a conflict test on stored statistics (C-ICLMATH-12) give a reliable trigger for "revise vs protect"? How does
   it compare with Titsias-style learned drift γ on streams with genuine mechanism changes?
