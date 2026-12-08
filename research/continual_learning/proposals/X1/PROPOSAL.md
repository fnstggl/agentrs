# X1 — Additive Evidence Networks: learning as a commutative fold over an append-only feature ledger

Team ARCH-X1 (independent architecture discovery, Round 1). Lens: the learning operator and the
parametrisation. This was written without reading `lit/`, `theory/`, `audit/`, other proposals or
`kb/claims.md` (independence rule). Proofs are in `APPENDIX_PROOFS.md`. The prototype and how to run it are in
`proto/` (`proto/README.md`), and raw results are in `proto/results/` (tables: `proto/results/SUMMARY.md`).
KB entries are staged in `KB_ENTRIES.md` because this round's brief limits X1 to `proposals/X1/`. The worktree
commit at the time of writing is `ffcc516d9`. Evidence tags follow `README.md`.

## 0. Summary

**Diagnosis.** Gradient descent on shared dense parameters forgets for three separable reasons.
1. Its persistent state is a point estimate. A point estimate is not a sufficient statistic of past data, so
   the information about how strongly past data pinned each direction is thrown away.
2. Its update operator uses the wrong metric. Old/new interference is the Euclidean (NTK) cross-kernel instead
   of the posterior kernel.
3. Trainable hidden units move, which makes any stored record of old constraints stale.

Causes 1 and 2 can be removed exactly. Cause 3 cannot be removed with any bounded additive state
(Theorem 1, Corollaries 1–2 [THM-ours]).

**Theorem.** Suppose a learner's state is an additive sketch of its data, S = Σ w_i s(d_i). It can reproduce
the joint-training objective, for every future dataset, **iff** the per-sample losses span a
finite-dimensional function space.
- For squared loss this holds **iff** the model has finite separation rank, h(x; θ) = ⟨φ(x), g(θ)⟩. In words,
  the output must be linear in a feature map that is fixed at the time the evidence is accumulated.
- A new feature can be admitted exactly without the raw history only if it is a linear combination of the old
  features on that history, or is silent on it (Prop. 2–3).

**Proposal: the Additive Evidence Network (AEN).** The persistent state is the evidence, not the weights.
1. An append-only **ledger of immutable feature families**: sparse multi-resolution codes on low-dimensional
   linear views of the input. Features are materialised lazily at first activation, so zero-padding is exact.
2. **Additive evidence**: A = Σφφᵀ (sparse) and b = Σφy. This is a commutative monoid, so it is
   order-invariant, mergeable between replicas and restart-safe.
3. **Weights as a materialised view**: w = (A+λI)⁻¹b, recomputed on demand.
4. **Representation growth only by transaction.** Discover a view from the residuals (AGOP of a small
   network), admit it as a new immutable family, validate on held-out data, then commit or roll back.

Nothing that exists is ever modified.

**Guaranteed, under stated conditions:**
- exact equality with joint ridge on the current ledger;
- order invariance;
- restart reproducibility;
- exact pruning;
- feature growth bounded by covering numbers of the visited region, not by the number of experiences.

**Only hoped:** that discovered views make the ledger expressive enough, and that growth tracks mechanisms
rather than tasks.

**Prototype results (3 seeds; numbers in §6).**
- **Exactness.** The guarantees hold to ≤ 7.6e-10 (absolute): incremental = batch joint ridge, task order is
  irrelevant, and a fresh-process reload reproduces the predictions.
- **The operator, not the parametrisation, is the main cause of forgetting.** On *identical* features,
  replacing sequential SGD with the exact evidence solve cuts mean forgetting about 80×, for both dense and
  sparse features.
- **Exactness is not adequacy.** On an inadequate basis, the exact learner still "forgets" through capacity
  competition: max forgetting 0.83 with random views.
- **AEN-1 view discovery works but loses to replay.** Residual-AGOP discovery with exact log admission closes
  90–98 % of the gap between random views and the oracle view in d = 32. Even so, AEN-1 stays 2–4× worse
  than MLP + replay on mean error, and its ledger becomes dense and large (7.9 M floats).
- **Against us:**
  - My pre-registered sparse tile basis lost badly to dense random-feature ridge. A smooth `hat` basis only
    ties it on mean error, though it gives the lowest worst-task error and forgetting of all the continual methods.
  - In d = 4 the evidence stayed 3.6× larger than the raw log after 1 000 tasks.
  - Approximate (reservoir) admission became numerically inconsistent as soon as the reservoir subsampled.
    The transaction guard rejected every such admission.
  - The local fix for changed mechanisms is a trade-off, not a fix.

**Challenge to the directive's hybrid** ("analytic heads + modular expansion"). It is right about the head and
wrong about the modules.
- A learned router is itself a drifting, forgettable function. Content-addressed sparse features cannot drift
  and need no task identity: the address *is* the input.
- Expansion must be append-only and transactional. Its exactness hinges on one checkable condition (Prop. 3),
  so the experience log is not optional for exact growth.
- One joint solve over the union of families is exact and gives backward transfer. Per-module isolation of
  heads is unnecessary.
- The prototype adds a correction: exactness (operator) and adequacy (representation) are separate axes. An
  exact learner on an inadequate or fixed basis still "forgets" through capacity competition (§6.2), so
  expansion is needed for the right reason (capacity), not for isolation.

## 1. Answers to Part 2 §2

1. **What fundamentally causes catastrophic forgetting?**
   - The three causes above, plus a fourth that the prototype makes visible: **capacity competition**. Even
     the exact joint solution on a fixed, inadequate basis moves old predictions when new data arrive (§6.2,
     AEN-0 with random views: max forgetting 0.47–0.79 under an exact operator).
   - Interference and generalisation are the *same* quantity, the cross-kernel of the update. Pure isolation
     removes transfer too. The goal is to make interference *correct*: weight it by the posterior uncertainty
     of old knowledge.
   - For linear-in-parameter models the exact operator is RLS. Forgetting relative to joint training is
     exactly the error of replacing (A+λI)⁻¹ by ηI. EWC keeps diag(A). The idealised OGD/GPM projector is the
     λ→0 limit Π_null(A). OWM uses the RLS correlation inverse itself (verified in Zeng et al. 2019)
     [THM-ours Prop. 1; PR].
   - For nonlinear-in-parameter models, EKF / online natural gradient is exact only to first order
     (Singhal & Wu 1988; Ollivier 2018) [THM-src].
2. **Can knowledge be represented so that learning is inherently additive?**
   - Yes, exactly for models that are linear in a fixed feature map (Theorem 1, Cor. 1). Knowledge is then
     (A, b), and learning is addition: commutative, mergeable across agents (a G-counter-type CRDT, Shapiro et
     al. 2011), and an identified datum can be removed exactly by subtraction.
   - Beyond that class, additivity costs either the raw data or accuracy [THM-ours].
3. **Can nonlinear computations be updated with exact functional preservation?**
   - Not by moving shared nonlinear parameters. A null-space step preserves outputs only to first order.
   - AEN instead keeps an exactly preserved *nonlinear function class*: features are immutable, nonlinearity
     is added by appending, and only linear coefficients are re-solved, jointly and exactly. Old predictions
     then change exactly when, and as much as, joint training on all evidence dictates. That is stronger
     than preservation, and it is the right criterion when evidence should revise an old prediction
     [THM-ours].
4. **Can an intelligence accumulate knowledge without proportional parameter growth?**
   - Growth ∝ experiences is avoidable. The evidence size depends on the ledger, which is bounded by covering
     numbers (Prop. 5).
   - Growth ∝ independent information is not avoidable: N random facts need Ω(N) bits.
   - The prototype shows that "bounded" can still be large. In d = 4 the ledger kept growing slowly (×2.4 from
     100 to 1 000 tasks), and the evidence stayed several times larger than the raw log (§6.3) [EMP-ours].
5. **Can capabilities emerge by composition?**
   - (a) A new target over the same inputs costs only a new b-column, O(D), because A is shared. This is
     exact reuse of all accumulated evidence for unseen objectives such as new reward functions or outcome
     metrics [THM-ours].
   - (b) Views over earlier families' outputs give depth by accretion, in the style of cascade-correlation,
     whose hidden units are frozen once added (Fahlman & Lebiere 1989 [PR]) [HYP, not prototyped].
   - (c) Composition of mechanisms for planning lies outside the head [HYP].
6. **Can representations evolve without invalidating knowledge?**
   - Yes, if evolution is append-only. Pruning and linear re-mixing are exact (Prop. 4).
   - A new nonlinear feature is exact only with backfill, or when it is silent on the past (Prop. 3).
   - Mutating a feature invalidates its statistics. Version; never mutate [THM-ours].
7. **What would an architecture designed from scratch for indefinite learning look like?** An event-sourced
   learner:
   - the experience log is the ground truth (where permitted);
   - the evidence is an exact materialised view of the log;
   - the weights are a cached view of the evidence;
   - representation changes are transactions on an append-only ledger (§2).
8. **Mathematical structures from outside ML?**
   - Sufficient statistics and Pitman–Koopman–Darmois (only exponential families admit fixed-dimension
     sufficient statistics) [THM-src].
   - Commutative monoids and CRDTs (order invariance, replica merge).
   - Event sourcing, materialised views and ACID transactions.
   - Kalman/RLS filtering (the exact operator).
   - CMAC/tile coding (Albus 1975), sparse distributed memory (Kanerva 1988) and multiresolution grid encodings
     (Müller et al. 2022): content addressing, where the co-activation graph bounds the cost of second-order
     statistics.
   - Adaptive mesh refinement and multigrid (hierarchical shrinkage, preconditioning).

## 2. Specification

**Persistent state.** A fresh process rebuilds everything else from this.

| component | content | update | size |
|---|---|---|---|
| ledger | ordered immutable families F_j = (id, view P_j ∈ ℝ^{d×r_j}, centre c_j, scale s_j, widths, #tilings, offset seed, basis kind `tile`/`hat`) | append (transaction) | O(Σ d r_j) |
| registry | content-addressed key (family, level, tiling, cell/corner) → index | grows at first activation | O(D) |
| evidence | A = Σφφᵀ (sparse symmetric), b = Σφy (one column per target), n, Σy² | addition | O(nnz(A) + D·#targets) |
| log (optional) | raw (x, y, provenance), append-only | append | O(N d) |
| reservoirs | bounded uniform samples for discovery / validation (log-free modes) | reservoir sampling | O(R d) |

**Forward computation.**
- For each family, level and tiling, compute grid coordinates g = ((x−c_j)P_j/s_j + o)/w_l.
- `tile` activates the one cell ⌊g⌋ with value 1. `hat` activates the 2^r corners of the cell with
  multilinear weights, a partition of unity.
- φ(x) is the sparse concatenation of these, plus a bias. Then ŷ = wᵀφ(x), with w = (A+λI)⁻¹b.

**Learning rules.**
- *Observe* (each experience): materialise new keys, then A += φφᵀ and b += φy. The cost is O(a²) for a active
  features. There is no learning rate, no optimiser state and no epochs.
- *Solve* (lazily, before predicting): Jacobi-preconditioned CG, warm-started, to a relative residual
  ≤ 1e-12. A sparse Cholesky is planned.
- *Consolidate* (on a schedule or a residual trigger):
  1. Fit a small MLP to the residual y − ŷ on the log (or a reservoir). Take the top-k eigenvectors V of its
     average gradient outer product (AGOP; cf. Radhakrishnan et al. 2024 [PR]).
  2. Propose a new family on the view V, with normalisation frozen at creation.
  3. Admit it in one of three modes:
     - *log*: exact backfill of the new rows/columns of A and b over the log;
     - *res*: an unbiased reservoir estimate of the historical blocks (approximate);
     - *zero*: zero-padding, exact only if the family is silent on the past.
  4. Commit if held-out error drops by at least 2 %. Otherwise roll back to a bit-identical snapshot.
- *Prune / compress* (planned): an exact sub-block re-solve, or exact linear transport (TᵀAT). Archive rather
  than delete until independent validation passes (directive §11).

**What grows, and how fast.**
- Features: at first activation, bounded by covering numbers.
- Families: only through validated transactions.
- nnz(A): within a `tile` family at most D(L·levels·2^r + 2). Across families it is bounded only by the data,
  which is a real cost (F4).
- A new target costs O(D).

## 3. Guarantees (assumptions stated) and hopes

- **G1 Joint equivalence** [THM-ours]. Assume every family was present from the start or was admitted in
  *log* mode. Then, for any stream order, the predictor equals the ridge solution on all data seen with the
  current ledger, up to the solver tolerance. Lazily materialised features do not break this (Prop. 2).
  Consequently R_AEN[t, i] = R_jointridge[t, i] for all t, i: no forgetting beyond what joint training on the
  same features shows. In *res* / *zero* modes, G1 holds only for families admitted exactly.
- **G2 Order invariance and merge** (Prop. 6).
- **G3 Restart.** The weights are a deterministic function of the persisted state.
- **G4 Exact prune and linear transport** (Prop. 4).
- **G5 Head plasticity** [THM-ours]. The head is ridge regression on fixed features: no dormant units, no
  optimiser state, no step-size decay. After n_new consistent samples, a one-feature posterior moves by the
  fraction n_new/(n_new+n_old+λ). Old evidence therefore acts as inertia (F2).
- **G6 Memory** (Prop. 5).
- **H1** [HYP] Residual-AGOP discovery finds the views that matter for CAM-like targets.
- **H2** [HYP] Sums of low-dimensional (possibly stacked) views are expressive enough for CAM's heads.
- **H3** [HYP] Growth tracks mechanisms, not tasks.
- **H4** [HYP] A change test on the evidence can revise changed mechanisms without damaging unchanged ones.
  The prototype only partly supports this (§6.4).

## 4. Failure analysis

- **F1 Curse of dimensionality of a view.** An r-dimensional view needs O((range/w)^r) cells, so views must stay
  low-dimensional (r ≲ 4–6). With random views (no discovery) AEN fails completely in d = 32 (§6.2). This is
  the kernel-method curse of dimensionality that networks avoid by learning low-dimensional representations
  (Ghorbani et al. 2020 [PR]).
- **F2 Contradictions and changed mechanisms.**
  - Commutative evidence has no notion of time. After a change it predicts a count-weighted average of the
    regimes and revises only by dilution.
  - Any learner that revises on recency must be order-dependent, so every remedy leaves the exact class.
  - Global exponential forgetting revises, but it also erodes unchanged knowledge. Our local surprise-gated
    re-weighting is an intermediate point on the trade-off, not a solution (§6.4).
- **F3 Discovery is ordinary SGD.** It is non-commutative and can find spurious views. Validation gating
  limits the damage but not the growth from false accepts, and it carries multiple-testing risk over long
  horizons.
- **F4 Evidence is not automatically smaller than the data.**
  - In d = 4, the evidence is about 11× the raw log after 100 tasks and 3.6× after 1 000 (§6.3).
  - The marginal evidence per sample stayed above the log's 5 floats per sample.
  - Evidence wins only when N(d+1) ≫ nnz(A): high-dimensional inputs with low-dimensional views (d = 32
    oracle view: about 0.24M floats of evidence vs 0.66M for the log), or much longer recurrent streams.
  - Cross-family co-activation densifies A.
- **F5 Log-free growth is approximate.** Zero-padding corrupts old predictions where the new family is active on
  old data. Reservoir backfill has O(R^{-1/2}) error and can lose positive definiteness (§6.2 measures both).
  Exact growth needs the log, consistent with Knoblauch et al. (2020) [THM-src].
- **F6 Numerics.** CG iterations grow with conditioning. Float accumulation over 10⁷ samples needs compensated
  summation or periodic re-accumulation from the log [PLANNED].
- **F7 Non-quadratic losses.** These have no finite additive statistic (Theorem 1). Use squared loss on one-hot
  targets (as ACIL/RanPAC do) or a Laplace approximation, which is not exact.
- **F8 Exactness is relative to the ledger.** On a poor ledger, AEN is exactly and reproducibly mediocre, and it
  still suffers capacity forgetting (§6.2). In this document "zero forgetting" never means more than "equal to
  joint ridge on the same features".
- **F9 Upstream drift.** If CAM's encoder changes, every view changes meaning. The encoder must be version-pinned
  as part of the ledger.
- **F10 Basis choice matters more than locality.** On a smooth target that is well specified for random
  Fourier features, a dense RFF basis beats piecewise-constant tiles by about 5× in nMSE at a fifth of the memory
  (§6.1). Smooth (`hat`) bases close part of the gap. Locality buys exact lazy growth and bounded co-activation,
  not accuracy.

## 5. Falsifiable predictions: as registered before the final runs, and outcomes

Predictions P1–P5 were written in the first draft of this file, before any final-seed run (dev seed 100 only).

| # | prediction (refutation criterion) | outcome on seeds 0–2 |
|---|---|---|
| P1 | incremental = batch joint ridge, permuted order, and fresh-process reload all agree to ≤ 1e-8 relative (refuted if > 1e-6) | **supported**: max abs. difference ≤ 7.6e-10 at prediction scale 2.4–3.7 (≤ 2.1e-10 relative), 6 runs |
| P2a | in the 2×2 {dense, sparse} × {SGD, exact} factorial, both SGD variants forget and both exact variants do not | **supported**: the exact solve cuts mean forgetting 84× (tiles) and 80× (RF) on identical features |
| P2b | at matched memory, sparse-exact beats dense-exact (refuted if dense RF ridge is at least as accurate) | **refuted** for the pre-registered tile basis (nMSE 0.059 vs 0.011 at 1.1 M floats). The hat basis (a dev-seed revision made before the final runs) ties RF on mean error, with 2× better worst-task error and 35–50× lower max forgetting |
| P3 | ledger growth ≪ experience over 1 000 recurrent shifts (refuted if D(1000)/D(100) > 3) | **not refuted** (ratio 2.37), but there is no saturation, and the evidence is 3.6× the raw log |
| P4 | random views fail in d = 32; discovered views close ≥ 80 % of the AEN-0 → oracle-view gap with G1 intact; zero-padding causes measurable forgetting | **main criterion met**: gap closed 90 / 98 / 96 %. But AEN-1 is 2–4× worse than MLP + replay. Zero-padding sub-prediction: mixed (§6.2) |
| P5 | after a mechanism change, local re-weighting fixes the changed half without hurting the unchanged half more than global forgetting does | **not refuted** (unchanged half +16 % vs +106 % for global forgetting), but the changed half is only 63 % revised and there are false revisions before the change |

**Planned decisive tests [PLANNED].**
- Stage 5–6 controlled MDPs with known factored dynamics: one AEN head per next-state variable, with views
  discovered from residuals. *Refuted* if ledger growth is linear in tasks for a fixed mechanism set.
- 10⁴ shifts with recurrence.
- One-hot classification streams that need learned views.
- Log-free discovery from additive moments (Q-X1-1).
- **Baselines to beat** at matched memory and compute: replay, joint training, analytic ridge on frozen random
  features (RanPAC/ACIL-style; McDonnell et al. 2023, Zhuang et al. 2022 [PR]), and kNN/kernel regression over
  the raw log. The last one is the natural competitor given F4.

## 6. Prototype results [EMP-ours]

**Setup.**
- Seeds 0, 1 and 2; numbers below are mean ± sd over the three seeds.
- Hyper-parameters were chosen on dev seed 100 only (`proto/results/dev_tune_*`).
- Errors are MSE against the noiseless target. nMSE = MSE / Var(y).
- Forgetting is computed from the full R[t, i] matrix, which is evaluated on all 100 tasks after every task.
- The lane was shared with many other jobs, so wall times are about 5× CPU time.
- Full tables are in `proto/results/SUMMARY.md`; per-seed JSON (including R) is in `proto/results/`.

### 6.1 Exp1: operator vs parametrisation (d = 4, 40 recurring regions, 100 task shifts)

Same features, different operators: {dense random Fourier features, sparse tile codes} × {sequential SGD/Adam,
exact evidence solve}. MLP baselines and the smooth `hat` basis are also shown.

| method | final nMSE | worst-task MSE | mean forgetting | max forgetting | persistent floats |
|---|---|---|---|---|---|
| sparse × SGD (TileSGD) | 0.109 ± 0.033 | 0.277 ± 0.085 | 0.0287 ± 0.0076 | 0.152 ± 0.036 | ≈ 0.05 M (weights) |
| sparse × exact (AEN-0 tile, 4 levels) | 0.059 ± 0.016 | 0.119 ± 0.042 | 0.00034 ± 0.00009 | 0.0038 ± 0.0013 | 1.13 M evidence |
| dense × SGD (RF-SGD, D = 1478) | 0.184 ± 0.13 | 0.70 ± 0.69 | 0.151 ± 0.13 | 0.66 ± 0.64 | 1.5 k |
| dense × exact (RF ridge, D = 1478) | 0.0107 ± 0.011 | 0.056 ± 0.063 | 0.0019 ± 0.0026 | 0.035 ± 0.049 | 1.10 M evidence |
| dense × exact (RF ridge, D = 675) | 0.0131 ± 0.011 | 0.050 ± 0.061 | 0.0021 ± 0.0024 | 0.026 ± 0.030 | 0.23 M evidence |
| **AEN-0 hat** (3 levels) | 0.0116 ± 0.006 | **0.026 ± 0.019** | **0.00009 ± 0.00008** | **0.0007 ± 0.0005** | 0.55 M evidence |
| MLP sequential | 0.139 ± 0.062 | 0.563 ± 0.37 | 0.108 ± 0.073 | 0.52 ± 0.37 | 67 k params (+134 k Adam state) |
| MLP + replay (1 k buffer) | 0.0126 ± 0.0032 | 0.052 ± 0.030 | 0.0040 ± 0.0011 | 0.021 ± 0.008 | + 5 k buffer |
| MLP + replay (all data) | **0.0080 ± 0.0015** | 0.037 ± 0.027 | 0.0019 ± 0.0001 | 0.012 ± 0.004 | + 0.1 M buffer |
| MLP joint (offline reference) | 0.0025 ± 0.001 | 0.013 ± 0.010 | — | — | all data |

- **Exactness (P1 supported).** For AEN-0 (tile and hat) on every seed, the maximum absolute prediction
  differences over 20 000 test points (prediction scale 2.4–3.7) were:
  - vs. an independent batch path (LSQR on the full design matrix, never forming A): ≤ 7.6e-10;
  - vs. a randomly permuted task order: ≤ 6.8e-10;
  - vs. a fresh process that reloaded the evidence and re-solved cold: ≤ 6.8e-10.
  - The CG relative residual was ≤ 1e-12.
  - One honest note: the first version of the reload check used a sparse LU. At D ≈ 5·10⁴ it had catastrophic
    fill-in: two seeds hung for 40 minutes at about 3 GB and had to be killed and rerun with CG (logs
    `*_crashed_LU_restartcheck.log`). Direct factorisation is not viable for these ledgers (F6).
- **The operator is the main cause of forgetting (P2a supported).**
  - On identical features, replacing SGD with the exact solve cuts mean forgetting 84× for sparse tiles
    (0.0287 → 0.00034) and 80× for dense RF (0.151 → 0.0019).
  - The parametrisation matters second: under SGD, sparse features forget 5× less than dense ones.
  - Under the exact operator, growing local capacity (AEN) still forgets 5–20× less than fixed-size RF. The
    remaining "forgetting" of exact learners is capacity competition, not interference: R moves only because
    the joint solution re-allocates finite capacity.
- **Sparse-beats-dense at matched memory (P2b) is refuted for the pre-registered tile basis.** Tiles reach
  0.059 at 1.1 M floats; RF ridge reaches 0.011 at the same memory and 0.013 at 0.23 M. Piecewise-constant
  cells are a poor basis for a smooth target. The target here is also *well specified* for random Fourier
  features: a sum of sinusoids with Gaussian frequencies is exactly their prior.
- **The hat basis was introduced after this failure appeared on the dev seed, but before any final run.** It
  matches RF ridge on mean error (0.0116 vs 0.0107–0.0131; not distinguishable with 3 seeds), has 2× lower
  worst-task error, and has 35–50× lower max forgetting. It does **not** beat MLP + full replay on mean error
  (0.0080), and is far from offline joint MLP training (0.0025).
- **Interpretation.** Exactness buys *uniform* retention: the lowest worst-task error and the lowest
  forgetting of every method. It does not buy accuracy; accuracy comes from the basis.

### 6.2 Exp2: representation growth (d = 32 ambient, k = 2 relevant directions, 100 task shifts)

Inputs are x = U*s + nuisance with U* ∈ ℝ^{32×2} unknown. Targets are y = g(s) + noise, and tasks are blobs in
s-space. Every AEN variant starts from one random 2-D view family.
- AEN-1 runs a consolidation step at t ∈ {3, 10, 20, …, 90}.
- Its views are tile families (3 levels × 4 tilings) on the top-2 AGOP directions of a residual MLP.
- 10 % of each task is held out for transaction validation, so AEN-1 trains on 90 % of the data while the
  baselines use 100 %.

| method | final nMSE | worst-task MSE | mean forgetting | max forgetting | persistent floats |
|---|---|---|---|---|---|
| AEN-0, random view only | 1.06 ± 0.03 | 2.54 ± 1.8 | 0.049 ± 0.022 | 0.83 ± 0.38 | 0.06 M |
| AEN, oracle view (U* given; reference only) | 0.0117 ± 0.0087 | 0.036 ± 0.011 | 0.00005 | 0.0006 | 0.24 M |
| **AEN-1 log** (exact backfill) | 0.069 ± 0.051 | 0.077 ± 0.010 | 0.00074 ± 0.00036 | 0.010 ± 0.010 | 7.9 M evidence + 0.59 M log |
| AEN-1 res (reservoir 2 k) | 0.241 ± 0.014 | 0.34 ± 0.11 | 0.0070 ± 0.0042 | 0.090 ± 0.045 | 2.2 M + 0.07 M reservoir |
| AEN-1 zero (zero-padding) | 0.56 ± 0.26 | 1.03 ± 0.64 | 0.019 ± 0.011 | 0.45 ± 0.36 | 1.1 M + 0.07 M reservoir |
| RF ridge, D = 1478, ℓ = 16 (ℓ = 8: 0.33) | 0.294 ± 0.034 | 0.60 ± 0.22 | 0.019 ± 0.007 | 0.49 ± 0.22 | 1.1 M |
| MLP sequential | 0.157 ± 0.030 | 0.62 ± 0.42 | 0.055 ± 0.025 | 0.56 ± 0.40 | 0.07 M |
| MLP + replay (2 k) | 0.026 ± 0.016 | 0.059 ± 0.003 | 0.0013 ± 0.0003 | 0.018 ± 0.011 | + 0.07 M |
| MLP + replay (all) | **0.019 ± 0.012** | **0.029 ± 0.010** | 0.0011 ± 0.0003 | **0.0054 ± 0.0012** | + 0.66 M |
| MLP joint (offline reference) | 0.026 ± 0.014 | 0.031 ± 0.004 | — | — | all data |

- **Exactness does not prevent forgetting on a bad basis.** With random views AEN fails completely (nMSE ≈ 1,
  no better than predicting the mean). Its max forgetting of 0.83 is the largest of any method, despite the
  exact operator. This is pure capacity competition (F8): exactness and adequacy are independent axes.
- **Discovery works (P4 main criterion met).** Residual-AGOP discovery with exact log admission closes 90 %,
  98 % and 96 % of the AEN-0 → oracle-view gap on seeds 0, 1 and 2. Four views were admitted per seed:
  - the first one or two cut validation error 2–5×;
  - later ones are small refinements;
  - 4–6 proposals per seed were rejected by the validation gate.
- **But AEN-1 loses to the strongest baseline.** It is 2–4× worse than MLP + replay on mean nMSE on every
  seed, and its worst-task error (0.077) is also worse. The oracle-view AEN beats every MLP (0.0117), so the
  deficit is the quality of the discovered views and the redundancy of the ledger, not the analytic head.
- **AEN-1's memory is large.** Five mutually co-active families make A dense across families: 7.9 M floats,
  about 33× the oracle-view evidence. Exact pruning of the random and redundant families (Prop. 4) was not
  implemented [PLANNED].
- **AEN-1's max forgetting (0.010) exceeds full replay's (0.0054)**, though its mean forgetting is lower.
  Admitting a family changes the ledger, and the validation gate checks only the average.
- **Approximate admission fails, and the transaction guard catches it.**
  - Reservoir backfill is exact while the reservoir still holds the whole history: the t = 10 admission was
    fine.
  - Once it subsamples (n > 2 000), the estimated cross-blocks are inconsistent with the exact old block. Every
    later proposal then produced a catastrophically wrong solve, with validation MSE 35–95 000× worse. This is
    the definiteness failure predicted in F5.
  - The validation gate rejected all of them, so *no damage was committed*. That is a concrete demonstration
    of why growth must be transactional.
  - The zero mode's accept decision used the res estimate, which is a design confound. On top of that:
    - Once a zero-padded family is committed, the evidence no longer corresponds to *any* dataset, so every
      later backfill estimate is inconsistent with it.
    - On seeds 0 and 2, zero mode therefore rejected everything after its first admission (t = 3). It ended
      at nMSE 0.67 / 0.74, against 0.22 / 0.25 for res, with max forgetting 0.62 / 0.70 against 0.13 / 0.04.
    - On seed 1, where both modes admitted the same single family, zero-padding was as good as the reservoir
      estimate (0.265 vs 0.250, max forgetting 0.039 vs 0.103).
  - So P4's zero-padding sub-prediction is **mixed**. Inexact admission is not automatically harmful: on a
    stationary stream with recurring regions, a family fitted only on later data estimates the same function.
    But inexactness **compounds**: it poisons every later exact operation on the evidence. This is the
    strongest practical argument for keeping the log [EMP-ours].

### 6.3 Exp1b: growth over 1 000 recurrent task shifts (AEN-0 tile, 4 levels)

| tasks | samples | features D | nnz(A) upper | evidence floats | raw log floats | MSE on first 100 tasks |
|---|---|---|---|---|---|---|
| 100 | 20 k | 52.7 k ± 1.8 k | 1.02 M | 1.13 M | 0.10 M | 0.052 ± 0.021 |
| 400 | 80 k | 95.6 k ± 4.3 k | 2.25 M | 2.45 M | 0.40 M | 0.027 ± 0.009 |
| 1000 | 200 k | 125 k ± 5.7 k | 3.39 M | 3.64 M | 1.00 M | 0.017 ± 0.005 |

- D(1000)/D(100) = 2.37 against a 10× increase in experience (P3 not refuted). nnz/D stays about 27.
- Error keeps falling, so there is no loss of plasticity.
- **Negative result (F4).** Growth does not saturate, because Gaussian tails keep reaching new finest cells.
  Here, in 4-D, the evidence is 3.6× *larger* than the raw log, and its marginal cost (≈ 8 floats per sample
  between t = 700 and 1 000) still exceeds the log's 5 floats per sample.
- The design consequence is that fine levels should be refined adaptively, where residual evidence warrants
  it, and not materialised everywhere [PLANNED]. Late-refined cells are not silent on the past (Prop. 3), so
  this needs the log or an explicit approximation.

### 6.4 Exp3: contradictory evidence (mechanism change on half the input space after task 50)

| method | MSE changed half (new truth) | MSE unchanged half | unchanged half, just before the change |
|---|---|---|---|
| AEN commutative (= joint ridge) | 0.852 ± 0.046 | 0.064 ± 0.015 | 0.069 ± 0.023 |
| AEN + global exponential forgetting (γ = 0.9 per task) | **0.195 ± 0.094** | 0.132 ± 0.067 | 0.103 ± 0.033 |
| AEN + local surprise-gated re-weighting | 0.315 ± 0.051 | 0.074 ± 0.016 | 0.085 ± 0.023 |
| MLP sequential | 0.122 ± 0.025 | 0.107 ± 0.040 | 0.282 ± 0.093 |
| MLP + replay (all data) | 0.513 ± 0.17 | **0.023 ± 0.003** | 0.016 ± 0.006 |

- As predicted (F2), commutative evidence and full replay both *average* the regimes and do not revise.
- Local re-weighting revises 63 % of the way and costs the unchanged half +16 %. Global forgetting revises
  further, but doubles the unchanged-half error.
- Local re-weighting also makes false revisions *before* the change (+23 % on the unchanged half), because
  approximation residuals look like contradictions.
- P5's refutation criterion is not met: it damages the unchanged half less than global forgetting does. Still,
  it is a better trade-off, not a solution. A principled change test (posterior predictive variance, era
  versioning with reversible archives) remains open (Q-X1-2).

### 6.5 Empirical claims

C-X1-7 … C-X1-14 are listed with their result files in `KB_ENTRIES.md`.

## 7. Mapping to CAM (sketch, [HYP])

CAM's predictive heads consume a belief vector b ∈ ℝ^D, candidate-action embeddings e_a and a goal embedding
([CODE cam_live/src/cam_live/learning_api.py:28-41@ffcc516d9], the DecisionBatch fields `b`, `e_a`, `b_next`).
An AEN head would work as follows:
- input x = (b, e_a) from a **version-pinned** encoder;
- targets are outcome metrics, reward and Δb, one b-column each, all sharing A;
- views are discovered from residuals;
- consolidation runs on CAM's experience store, which serves as the log.

It would replace only the fast/experiential heads, while the backbone stays frozen and versioned (F9). Because
of the independence rule, this mapping was not checked against an audit (Q-X1-3).

## 8. Verdict for Round 2 (author's view; to be challenged)

**Keep:**
- the evidence-as-state principle, with an exact analytic head and transactional, validation-gated growth;
- the append-only log as ground truth. It is needed for exact growth (Prop. 3, Exp2), and inexactness was
  shown to compound.

**Drop:**
- piecewise-constant tiles as the default basis;
- reservoir-estimated backfill.

**Fix next:**
1. Exact pruning of redundant and random families, to stop the cross-family densification seen in Exp2.
2. Better view discovery: compare AGOP with moment-based, order-invariant discovery (Q-X1-1). The oracle-view
   AEN beats every MLP baseline, so discovery is the bottleneck.
3. Adaptive refinement in place of fixed fine levels.
4. A calibrated change test (Q-X1-2).

**What must be beaten:** on mean accuracy, MLP + reservoir replay won both regression benchmarks. AEN's
demonstrated advantages are narrower:
- uniform retention (lowest worst-task error and forgetting on Exp1);
- exactness, order invariance and restart reproducibility;
- one-pass updates with no epochs.

Whether those properties outweigh accuracy at CAM scale is a question for the evaluation teams, not for this
team.

## References

Every reference was fetched and checked for this proposal; the URL list is in `APPENDIX_PROOFS.md` §R.
- Albus 1975, J. Dyn. Sys. Meas. Control 97(3).
- Darmois 1935, C. R. Acad. Sci. Paris 200 — **primary source not verified**.
- Dasgupta, Stevens & Navlakha 2017, Science 358.
- Doan et al. 2021, AISTATS, PMLR 130.
- Dohare et al. 2024, Nature 632.
- Engel, Mannor & Meir 2004, IEEE TSP 52(8).
- Evron et al. 2022, COLT, PMLR 178.
- Fahlman & Lebiere 1989, NIPS 2.
- Farajtabar et al. 2020, AISTATS, PMLR 108.
- Ghorbani et al. 2020, NeurIPS 33.
- Kanerva 1988, MIT Press.
- Kirkpatrick et al. 2017, PNAS 114(13).
- Knoblauch, Husain & Diethe 2020, ICML, PMLR 119.
- Koopman 1936, Trans. AMS 39(3).
- McDonnell et al. 2023, NeurIPS 36.
- Müller et al. 2022, ACM TOG 41(4).
- Ollivier 2018, Electron. J. Statist. 12(2).
- Pitman 1936, Proc. Camb. Phil. Soc. 32(4).
- Radhakrishnan et al. 2024, Science 383.
- Saha, Garg & Roy 2021, ICLR.
- Shapiro et al. 2011, SSS, LNCS 6976.
- Singhal & Wu 1988, NIPS 1.
- Zeng et al. 2019, Nat. Mach. Intell. 1(8).
- Zhuang et al. 2022, NeurIPS 35.
