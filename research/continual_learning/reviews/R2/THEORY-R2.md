# THEORY-R2 — mathematical audit of the six Round-1 proposals (Round 2, session 2)

Reviewer: THEORY-R2 (authored nothing in this lab). Lens: every theorem, proposition, lemma, corollary and stated
guarantee of X1, X2, X3, H1, H2, H3 — scope, assumptions, function class, verdict. CPU 51, 1 thread.
Inputs read: `proposals/X1/{PROPOSAL,APPENDIX_PROOFS}.md`, `proposals/X2/PROPOSAL.md` (App. A), `proposals/X3/PROPOSAL.md`
(§2.1, §3, App. A), `proposals/H1/PROPOSAL.md` (FINAL, §0–§3), `proposals/H2/PROPOSAL.md` (§1–§3),
`proposals/H3/PROPOSAL.md` (§1–§2), the prototypes where a statement refers to code, and the existing theory
(`theory/FORGETTING_THEORY.md` = FT, `theory/RETENTION_GUARANTEES.md` = RG, `theory/ICL/ICL_EXTENSIONS.md` = ICL).
New theory written in this round: `theory/ROUTING_IMPOSSIBILITY.md` (= RI) and `theory/FORGETTING_TAXONOMY.md` (= TX).
Executable checks: `reviews/R2/checks/THEORY-R2_*.py` with `.out` / `.json` next to them (§9). Every check ran with
`taskset -c 51`, one BLAS/torch thread, and took < 2 CPU-min.

**Verdict vocabulary.** *correct* — the statement and proof hold under the stated assumptions; *correct but overbroad
as stated* — the mathematics is right, but a title, gloss or consequence claims more than was proved;
*gap in proof* — the conclusion may be true but the proof does not establish it (or needs an unstated assumption);
*wrong* — a counterexample refutes the statement as written. Hidden assumptions are listed even for correct results.

**Scope codes** used in the tables. Domain: `S` finite protected samples, `R` an input region (possibly open; certified by
structure), `D` a task distribution / fresh samples, `O` objective level (equality with a joint objective or posterior,
no per-input claim). Arithmetic: `ex` exact arithmetic, `tol` floating point within a tolerance, `bit` bitwise identity
under a pinned numerical environment. Routing: `nr` no routing involved, `fr` fixed (content-addressed, data-independent)
routing, `hr` history-conditioned routing inferred by the learner, `or` oracle / privileged routing.

---------------------------------------------------------------------------------------------------------------------

## 0. Summary of findings

Counts over the 79 audited rows of §1–§6: 46 correct; 17 correct but overbroad as stated; 8 wrong (X1 F7, X2 §0/Q2,
X2 Q3, X3 T4, H1 T4(iv), H2 Cor 1(ii), H3 A5 capacity constant, H3 A7); 6 with a gap in proof (X3 T2 end-to-end, X3 T3,
X3 T4, X3 T5, H1 T2(c), H3 A3 duality); 4 statements that are not theorems (heuristic, empirical or modelling choice;
none mislabelled except as noted in the rows). X3 T4 counts as wrong and gap, H1 T2(c) as overbroad and gap.

The ten most consequential results (all with executable evidence; §7 holds the corrected statements and proofs):

1. **X3 T4 (time-uniform false-spawn bound) does not hold under X3's own assumption A5 as stated.** The proof needs
   *Bayesian* well-specification (data drawn from the version's posterior predictive); §2.1 states A5 as *frequentist*
   well-specification. With X3's prior and τ_new = 10, a true noise scale 2–8× the prior's, and a freshly spawned version
   (1–20 committed samples), the per-start false-spawn probability is **16× to 11,800× the bound e^-10** (7.4e-4 to 0.54;
   Bayesian control: 0 / 100,000) [EMP-ours, `THEORY-R2_x3_spawn_window_sf`]. Corrected bound with an explicit regret
   term in §7.3 [THM-ours]. This bears directly on X3's duplicate-version growth.
2. **X3 T3 "with an adaptively chosen window"**: the Markov/Ville argument covers a fixed start; choosing the start from
   the data raises the misidentification probability from ≤ e^-η (0.05–0.14) to **0.55–0.97** in streams of 500–2000
   steps [EMP-ours]. Correct with a fixed start, or with a union bound over starts (§7.4).
3. **H2 Corollary 1(ii) (per-query certificate) is wrong for H2's default signature gate once a bank is sealed and a
   new one appended**: an unregistered input whose newest-bank footprint is fully locked reads the next bank. Using H2's
   own `SlotMemLearner`: **247 of 271** certified inputs with unregistered footprints changed (max |Δ| 3.7); with the
   `mask` gate 0 of 5,060 [EMP-ours, `THEORY-R2_h2_certificate_capacity`]. Theorem 1 itself (registered probes) is
   correct. Any "certified test fraction" reported with `gate="sig"` and growth overstates the guarantee.
4. **H2 capacity corollary is overbroad.** D ≤ N per bank holds for slot-granular write masking. "Capacity is set by
   exclusively owned parameters" is false for exact (real-arithmetic) protection — shared footprints with global
   null-space writes store **N** facts per bank (vs (H_m/m)N ≈ 0.34N exclusive, m = 8; tolerance 1e-13, not bitwise) —
   and for decision retention a linear unit with N weights realises random labels on **1.5N** inputs in 10/10 seeds
   [EMP-ours]. Corrected statement §7.8.
5. **X1 Corollary 2 / summary "cause 3 cannot be removed with any bounded additive state" is overbroad**: the proof is
   for tanh. A one-hidden-layer network with **quadratic activation and trainable hidden weights and biases** has a
   finite exact additive state (degree-≤2 monomial statistics): continual training from the statistics reproduces joint
   gradient training on raw data to 2.6e-15 while the hidden layer moves by 1.76 [EMP-ours]. Bias-free 1-D ReLU has
   separation rank 2. Corrected: with biases, finite iff the activation is a polynomial (§7.1).
6. **X1 F7 "non-quadratic losses have no finite additive statistic (Theorem 1)" is wrong**: Gaussian regression with
   unknown noise variance (state (n, A, b, Σy²) — the Normal-Gamma statistic X2 and X3 themselves use), Poisson
   rate, quartic loss all have finite loss span [EMP-ours, rel. err ≤ 3.5e-15].
7. **X2's §0/Q2 use of Pitman–Koopman–Darmois is wrong in both directions as stated** (the appendix A.2 statement is
   careful): (i) with X2's own definition of "additive" (any commutative monoid), Uniform(0, θ) has a bounded, exact,
   order-invariant, mergeable state (n, max y) and is not an exponential family; (ii) logistic regression *is*
   log-linear in a fixed statistic yet two designs with identical (n, Σ y x) have MLEs 0.28 apart — no bounded
   continual state exists. The correct conditional-model statement is X1 Thm 1 (§7.2) [THM-ours + EMP-ours]. The
   understatement side: bounded exact additive states support far more than ordinary linear regression (§7.2 list).
8. **H3 Prop A7 is wrong for ReLU / k-WTA units**: "silent birth" is an inequality for ReLU, possible with a full
   protected span; a new unit fitted a new input exactly with protected outputs **bitwise** identical [EMP-ours]. The
   claim "exact growth is linear in the protected count" fails accordingly (growth per novel region, ICL Q3.4).
9. **H1 T4(iv) (interference at saturation) has a wrong limit** (missing "1 +"): the stated formula is off by
   1.1× at N = 1.2D up to 85× at N = 100D; the corrected limit matches to ≤ 3e-11; interference per new fact is
   O(√D/N)|e_n| for isotropic features at N ≫ D, not O(1) [EMP-ours]. H1's Θ(min(Nd, D²)) storage claim has a gap
   (the proven bound is in bits, Ω(N log(K/N)) for N ≪ K); invariance of domain plus a generic-immersion condition
   closes it, and the condition holds numerically (Jacobian rank = min(Nd, K) for N = 2…40) (§7.10).
10. **Routing**: X3 T2, H3 C1 and every "protected module" guarantee reduce end-to-end retention to an identification
    probability that RI Thm R1 bounds below by min(π_k, π_k') (no information) and RI Thm Q3 by ½·e^{-W·KL} (window
    W). The X3 T3 Bhattacharyya upper bound is matched by a Bhattacharyya lower bound up to a factor 2 in the
    exponent (RI §3). A leak detector for evaluation follows (RI §6.3, negative control verified numerically).

Correct and load-bearing (checked line by line): X1 Thm 1, Cor 1, Prop 1–6 (with scope notes); X2 A.1, A.2(b,c), A.3,
A.4, A.5, A.7; X3 T1, T6, T5b; H1 T1, T2(a,b), T3, T4(i–iii), T5, T6, T7; H2 Thm 1, Prop 2, Prop 3; H3 A1, A2, A3
(bound), A5, A6, B1 (under its independence hypothesis), B2, C1.

---------------------------------------------------------------------------------------------------------------------

## 1. X1 — Additive Evidence Networks (`proposals/X1/PROPOSAL.md`, `APPENDIX_PROOFS.md`)

| id | faithful restatement | assumptions (explicit; *hidden*) | function class | scope | verdict | counterexample / corrected statement |
|---|---|---|---|---|---|---|
| X1-Thm1 | An objective-exact learner with an additive state S(D) = Σ w_i s(d_i) of dimension m exists iff dim F ≤ m, F = span{ℓ(·;d)} mod constants | real non-negative weights; objective-exactness for *all* weighted datasets; *m independent of N*; *exact arithmetic* | any per-sample loss family | O, ex, nr | **correct** | Proof checked (⇐ basis expansion; ⇒ kernel of c ↦ Σc_i s(d_i) split into positive/negative parts). With integer multiplicities and m allowed to grow with N, 2N power sums are exact for *any* loss (logistic rel. err 2.9e-16, check x1 (c)); X1's Hamel remark covers the N-independent case. Only real-*linear* additivity is covered (cf. X2-§0) |
| X1-§0 summary | "Suppose a learner's state is an additive sketch S = Σw_i s(d_i). It can reproduce the joint-training objective, for every future dataset, **iff** the per-sample losses span a finite-dimensional function space" | real weights and N-independent dimension *dropped*; "future dataset" stands for arbitrary non-negative real-weighted datasets | any loss | O | **correct but overbroad as stated** | True with Thm 1's hypotheses. Without them: integer multiplicities and an N-dependent state (2N power sums) are exact for every loss (check x1 (c)); the (⇒) direction constructs *real-weighted* past datasets (a continuity/genericity argument would be needed for integer data); and "reproduce the joint objective" (function-level) is stronger than reproducing the joint minimiser, which for convex losses is equivalent (FT Prop 4.4) but is not shown for non-convex ones |
| X1-Thm1 (ε) | (implicit reading) infinite loss span ⇒ no useful bounded additive state | — | analytic models | O, ex | **correct but overbroad if read approximately** | Exact statement only. For tanh networks on a bounded domain the centred loss matrix has ε-rank 22 / 45 / 68 / 91 at ε = 1e-3 / 1e-6 / 1e-9 / 1e-12 (θ ∼ N(0,1); 52–251 for θ ∼ N(0,25)) [EMP-ours]: ε-approximate additive states of moderate size exist on bounded domains (do not understate Thm 1 either) |
| X1-Cor1 | Squared loss: a finite objective-exact additive state exists iff h(x;θ) = Σ_j φ_j(x) g_j(θ) (finite separation rank); then (A, b, Σy²) suffice for any parametrisation g | y takes ≥ 2 values for every x; *scalar output (vector analogous)* | squared loss, any h | O, ex, nr | **correct** | (⇒) uses ℓ(θ;x,1) − ℓ(θ;x,0) = 1 − 2h; any two distinct y work |
| X1-Cor2 | "Networks with trainable hidden units admit no finite exact additive state"; proof: v ↦ tanh(vx_i) independent | proof: one tanh unit, scalar x | title: all networks with trainable hidden units | O, ex | **correct for tanh; title overbroad** | Quadratic activation with trainable W, c, a: exact state on degree-≤2 monomials (137 floats vs 5000 raw); GD from statistics = GD on raw data to 2.6e-15 while ‖ΔW‖ = 1.76; loss-span rank saturates at 8 (quadratic) and 4 (bias-free 1-D ReLU) vs growing for tanh/ReLU-with-bias [EMP-ours, x1 (a)]. Second hidden assumption: infinitely many distinct inputs — on a finite alphabet of K inputs any network (tanh included) has an exact 2K+1 state (independently shown by R2-NUM, `R2-NUM_on_X1_theorem_scope` E) [EMP-ours: R2-NUM]. Corrected statement §7.1 |
| X1-§0 "cause 3" | "Trainable hidden units move … cause 3 cannot be removed with any bounded additive state" | as Cor2 | as Cor2 | O | **overbroad** | Same counterexample: hidden units move, the stored record does not go stale because it lives on fixed monomial features |
| X1-Prop1 | Exact sequential update for a linear-in-parameter ridge model is RLS; interference kernel is φᵀP_tφ; λP_t → Π_null(A) as λ → 0; OWM uses the RLS inverse; EWC keeps diag(A); "forgetting relative to joint training is exactly the error of replacing P_t by ηI" | linear in parameters; λ > 0 | linear-in-parameters | O, ex, nr | **correct; last clause overbroad** | Limit identity proven. The "exactly the error" clause holds for one step from a common w_{t−1}; along a trajectory the iterates differ and errors compound — informal. EWC ≡ diag(A) only for the linear-Gaussian Fisher at the optimum |
| X1-Prop2 | A feature with ψ(x_n) = 0 on every past input can be zero-padded exactly; AEN materialises at first activation | *family defined (grid offsets, widths) before any data*; *"first activation" in stream order including earlier rows of the same batch* | tile/indicator/compact-support features | O, ex | **correct** | Agrees with FT Thm 7.2(b) and X2 A.3. Families admitted later (AEN-1) fall under Prop 3, not Prop 2 |
| X1-Prop3 | Statistics of (φ, ψ) are a function of (A, b) for all histories iff ψ ∈ span(φ); for a particular history iff ψ restricted to it is in that span. "Consequence: admitting a genuinely new nonlinear feature requires backfill or silence; anything else is an approximation" | real non-negative weights; y free given x | fixed φ | O, ex | **correct; consequence overbroad** | The consequence omits exact admission of features inside the span of a *tracked reservoir* (FT Thm 7.5), e.g. a pre-declared nonlinear bank or higher-order moments (ψ = φ_iφ_j is exact if Σφ^{⊗4} is tracked) |
| X1-Prop4 | Pruning a subset of features and linear re-mixing z = Tᵀφ are exact | — | linear heads | O, ex | **correct** | "Exact" = exact ridge solution of the *reduced* model (predictions change; information is lost unless A is kept) |
| X1-Prop5 | nnz(A) ≤ D(c+1), ≤ Σa²; tilings: nnz ≤ D(L·n_levels·2^r + 2); D bounded by covering numbers of the visited region, not by #experiences | axis-aligned grids with halving widths | AEN tile families | memory | **correct** | Interval of width w_l meets ≤ 2 cells per axis of a same-or-coarser grid ⇒ 2^r. D grows with the covering number of the visited region, which is unbounded if exploration keeps expanding |
| X1-Prop6 | (A, b, n, Σy²) sums ⇒ order invariance, exact merge (CRDT), restart reproducibility | exactly-once delta delivery (stated) | — | O, ex / tol | **correct** | FP sums are not associative: equality is to tolerance (measured ≤ 7.6e-10), bitwise only for integer statistics |
| X1-G1 | R_AEN[t,i] = R_jointridge[t,i]: "no forgetting beyond what joint training on the same features shows" | families present from t = 0 or admitted in log mode; *λ fixed*; *solver tolerance (CG)* | ridge on the ledger | O, tol, fr | **correct** | Joint reference is the ledger at time t; later families change old predictions (by design) |
| X1-G5 | After n_new consistent samples a one-feature posterior moves by n_new/(n_new + n_old + λ) of the gap | unit one-hot feature | ridge | O, ex | **correct** | w_new = w_old + n_new(m_new − w_old)/(n_old + n_new + λ). Consequence: revision only by dilution; plasticity ∝ 1/n (X1 F2) |
| X1-F7 | "Non-quadratic losses have no finite additive statistic (Theorem 1)" | — | all non-quadratic losses | O | **wrong** | Gaussian NLL with unknown variance (rel. err 1.0e-15, MLE diff 1e-15), Poisson NLL (state (n, Σy)), quartic loss (4th-order moments, 15 numbers for d = 2) [EMP-ours, x1 (b)]. Correct: "losses whose span is infinite-dimensional (logistic/softmax over infinitely many covariates, Huber, hinge)". Independently found by R2-NUM (`R2-NUM_on_X1_theorem_scope` A1, A2) |
| X1-router | "Content-addressed sparse features cannot drift and need no task identity: the address is the input" | fixed tiling | — | R, fr | **correct (fixed routing)** | Satisfies RG R3. By RI Thm R1 a router that sees only x cannot separate regimes with the same input law; AEN averages them (X1 F2, X3 T7) |

## 2. X2 — LACE (`proposals/X2/PROPOSAL.md`, App. A)

| id | faithful restatement | assumptions (explicit; *hidden*) | function class | scope | verdict | counterexample / corrected statement |
|---|---|---|---|---|---|---|
| X2-A.1 | State a commutative-monoid fold ⇒ permutation invariance, shard mergeability, retraction if a group | exact arithmetic (stated) | any fold | O, ex | **correct** | Trivial and load-bearing. Integer counts give bitwise invariance |
| X2-A.1 Cor | For any task order R[t,i] = J_t(i); forgetting relative to joint training ≡ 0 | *Pred fixed; state is the fold* | LACE static | O | **correct for the static learner; overbroad as applied to LACE** | The fork layer (rule 3) is a greedy sequential assignment, not a fold: the same 200 samples in two orders gave 2 vs 2/3/4 contexts and prediction differences 0.51–0.93 using X2's own `ForkLACE` [EMP-ours, x2 (c)]. Promotion "every 5 tasks" is also order/schedule-dependent |
| X2-§0/Q2 | "Additive and exact and bounded forces (by PKD) a model log-linear in a fixed statistic T(x,y)" | PKD conditions dropped in §0/Q2 (kept in A.2(a)) | all models | O | **wrong as stated (both directions)** | (i) max-monoid: Uniform(0,θ), state (n, max y), bounded, exact (0 mismatches), order-invariant and mergeable, not an exponential family [x2 (a)]; (ii) logistic regression is log-linear in a fixed statistic, yet same (n, Σyx) and different designs give MLEs 0.28 apart [x2 (b)]. Corrected: §7.2 [THM-ours] |
| X2-A.2(a) | PKD: i.i.d. family with parameter-independent support + regularity, fixed-dimension sufficient statistic ⇒ exponential family; transfer to conditional models [HYP] | as stated | i.i.d. parametric | O | **correct as cited** [THM-src as cited by X1/X2; not re-fetched here] | The [HYP] transfer is answered by X1 Thm 1 (real-linear states): finite iff span{A(·;x)} finite mod affine (§7.2). It is *about sufficiency for θ*, not about a continual objective: design-dependent log-partitions are the obstruction |
| X2-A.2(b) | CPT family: the (x_S, y) count table is sufficient; BMA over S: union of tables | finite cardinalities | CPTs, Dirichlet | O, ex | **correct** | Finite 𝒳 makes span{A(·;x)} finite (§7.2) |
| X2-A.2(c) | Additive multi-group readouts need co-occurrence statistics of order ≤ 2k | — | additive logits / ridge | O | **correct** | — |
| X2-A.3 | Lazy instantiation is exact (ridge, Dirichlet); "zero-padding is exact iff the new feature vanished on all past inputs" | λ > 0 | fixed dictionary | O, ex | **correct but overbroad as stated (quantifier: "iff" holds for all targets, not for particular data)** | For particular data equality can hold otherwise (e.g. all historical targets 0 with λ > 0 gives w = 0 both ways). Matches FT Thm 7.2(b,c) |
| X2-A.4 | Chain rule ⇒ incremental log evidence = batch evidence for any order; structure posterior is a function of the counts | Dirichlet-multinomial conjugacy | CPT BMA | O, ex | **correct** | Numerically, `ForkLACE` accumulates S += Δ in float (order-dependent last bits); `LACE.scores()` recomputes from counts (order-invariant) |
| X2-A.5 (P4) | ‖p' − p‖₁ ≤ 2 TV(w', w) + Σ_S w_S ‖p'_S − p_S‖₁; with fixed structure predictions at x are bitwise unchanged by data not touching x's cells | *fixed context assignment* | LACE | R, bit, fr | **correct** | Bound checked (Σ(w'−w)=0 not even needed) |
| X2-A.6 (P5) | Fork after ≈ log(n_κ/α)/δ contradicting samples; novelty alone does not fork | expectation argument (labelled heuristic) | LACE forks | — | **heuristic, correctly labelled** | Consistent in order with the information lower bound d ≥ log(1/(2(α+β)))/KL of RI Thm Q5. The CRP term log n_κ grows with time: fork delay grows ~log t over 10⁴ shifts |
| X2-A.7 (T6) | Fano: n independent bits with a 2^B-valued state ⇒ P̄ ≥ h⁻¹(1 − B/n) | B counts the whole state | any learner | — | **correct** | Duplicates FT Thm 5.1. With the optional ledger B is unbounded; "aliased symmetrically, never by recency" holds only for the static fold |
| X2-Q1 | Forgetting relative to joint training occurs iff σ_T ≠ batch state; non-sufficiency and non-commutativity both necessary | — | — | — | **correct but overbroad (definitional)** | Must compare Pred(σ), not σ: a non-commutative update on a sufficient state (the ordered log) does not forget; a commutative fold on an insufficient statistic matches *its own* batch version yet loses to a richer joint learner (capacity) |
| X2-Q3 | Exact preservation holds *only* for (i) isolated modules, (ii) function-preserving reparametrisations, (iii) linear-in-parameters over a frozen dictionary | — | nonlinear nets | S/R | **wrong as an exhaustive list** | Omits layer-wise input-space projection, exact on finite protected samples in shared nonlinear weights (FT Thm 3.4, ICL E1, H3 A1), ReLU polyhedral protection (ICL E4), certified-inactive units / hard gates on regions (FT Prop 2.9, 1.5b), retraction onto the level-set manifold (FT Thm 2.7). The first-order Jacobian clause is correct (FT Prop 2.4) |
| X2-§2.5 | A prediction is a function of (statistics, schema, encoder releases); re-evaluating after restart is bit-for-bit unless statistics changed | pinned numerics | LACE | R, bit | **correct** | — |
| X2 understated | (implicit) bounded additive exactness ≈ "linear regression / CPTs only" | — | — | O | **understated** | Bounded exact additive states also exist for: every exponential family without covariates; Gaussian/Normal-Gamma regression with unknown variance; multivariate Gaussians (graphical models); polynomial losses in θ; polynomial-activation networks with trainable hidden layers (§7.1); finite-input conditional models; Bayesian model averages over finitely many such models; idempotent (max/min) folds for version-space and support-type objectives (§7.2) |

## 3. X3 — Versioned Factored Mechanism Library (`proposals/X3/PROPOSAL.md` §2.1, §3, App. A)

| id | faithful restatement | assumptions (explicit; *hidden*) | function class | scope | verdict | counterexample / corrected statement |
|---|---|---|---|---|---|---|
| X3-T1 | Commits to a version give exactly the batch NIG posterior of its multiset, independent of order/batching | conjugacy; immutable feature bank | NIG-linear on fixed RFF | O, ex/tol | **correct** | FP: summation bound stated; measured 3.1e-15 |
| X3-T2 (invariant) | If no commit/merge touches (v_1..v_J) in [t1, t2], that assignment's predictor is identical for every input | deterministic numerics | VFML | R (all inputs), bit, conditional on assignment | **correct** | — |
| X3-T2 (end-to-end) | E[loss_t2] ≤ E[loss_t2 \| A] + P(Aᶜ)L_max = loss_t1(v) + P(Aᶜ)L_max | *0 ≤ loss ≤ L_max*; *same query law at t1, t2* | VFML | D, hr | **gap in proof (intermediate step wrong); conclusion correct with hidden assumptions** | E[loss \| A] ≠ loss_t1(v) in general (selection: A depends on the window, which is correlated with the query). Correct one-line proof: loss ≤ loss_v + L_max 1_{Aᶜ} ⇒ E[loss] ≤ E[loss_v] + L_max P(Aᶜ) (§7.11). Squared error / Student-t NLL are unbounded: L_max must be a clipped loss. P(Aᶜ) ≥ RI Thm R1/Q3 lower bounds, so the guarantee is vacuous exactly when versions are hard to tell apart |
| X3-T3 | With an adaptively chosen window and correct predictives, P(misidentified ∧ accumulated BC-evidence ≥ η) ≤ (Σ_j(M_j−1))e^{−η}; i.i.d.: ≤ ΣΣ(E BC)^W; independent of whether the joint combination was seen | A5 (predictives = truth), predictable inputs, A1 factorisation | NIG versions | hr | **correct for a fixed window; gap for adaptive window starts** | Markov on Z_W needs a fixed W (Ville covers a fixed start with any stopping end). Choosing the start from the data: 0.55 / 0.96 / 0.97 vs bound 0.050 / 0.050 / 0.135 (N = 500 / 2000 / 2000) [EMP-ours, x3]. Corrected §7.4. Tight up to a factor 2 in the exponent (RI Thm Q3) |
| X3-T4 | Under A5, P(spawn while the window comes from the active mechanism, one start u) ≤ e^{−τ_new}; E[#false spawns] ≤ N e^{−τ} | proof: *Bayesian* well-specification (posterior predictive = law of data); §2.1 states A5 as *frequentist* | NIG versions | hr | **gap in proof; wrong under A5 as stated in §2.1** | Frequentist, X3 prior (α = 1e-3, a0 = 20, b0 = 0.05), τ = 10, σ*² = 4/16/64× prior mean, n_past = 1/3/20: frequencies 7.4e-4 … 0.54 = **16×–11,800×** e^{−10}; Bayesian control 0/100,000 [EMP-ours, x3]. At τ = 1–3 with a prior-matched noise scale up to 2.6×. Corrected: P ≤ e^{−(τ−ρ)} + P(sup Reg ≥ ρ) with an explicit Gaussian regret bound (§7.3). Consistent field evidence: R2-ROUTE's runs of X3's own VFML on its (A5-violating) tanh world gave 2, 1, 0, 1, 2, 6 false spawns per 3,000-step run (mean 2.0) vs the summed bound 0.82 (`R2-ROUTE_on_X3_T4null`) [EMP-ours: R2-ROUTE] |
| X3-T5 | E[#modules] ≤ Σ_j M_j^visited + J N e^{−τ} + duplicates − merges; TML needs ≥ #distinct contexts; T5b: b ≥ Σ_j M_j log₂ P_ε | A5, A6 | VFML | memory | **accounting correct; "duplicates bounded via T3" is a gap; T5b correct** | T3 bounds known-vs-known errors; duplicates are fresh-vs-known decisions after a change, not covered by T3 or T4 (and T4 itself needs §7.3). T5b: deterministic learners answering within ε (randomised: Fano, FT Thm 5.1) |
| X3-T6 | ε_j-accurate mechanisms in TV ⇒ \|V − V̂\| ≤ γR_maxΣε_j/(1−γ)² for every reward and policy; model-greedy within twice that | A1 for the true and the model kernel; *TV = ½L1*; *ε uniform over the (s,a) both policies visit*; *exact model-optimal planning* | factored MDPs | D, ex | **correct** | Identity V − V̂ = γ(I−γP̂)⁻¹(P−P̂)V and coupling subadditivity checked. CEM planning adds its own error |
| X3-T7 | One least-squares model on two regimes (weights π, 1−π) converges to πf_1 + (1−π)f_2; error on regime 1 (1−π)²‖f_1−f_2‖²; forgetting factor λ: error grows "at rate 1 − λ^Δ" | same input law; *class convex (contains the mixture)*; *joint/batch LS or exact RLS, not sequential SGD*; *regime 1 seen ≫ 1/(1−λ) steps* | context-free regressors | D, ex | **correct with hidden assumptions; "no optimiser fixes this" overbroad** | Exact rate: predictor moves a fraction 1 − λ^Δ, error (1 − λ^Δ)²‖f_1 − f_2‖². Holds for models whose input does not identify the regime; context or history features restore a shared model (ICL Q7.4). This is the squared-loss instance of RI Cor R1.1 |
| X3-T8 | If mechanism j changes, ψ^π_i changes for every feature reachable from j within the horizon; connected graph ⇒ all | "generically" (proof only) | successor features | — | **correct only generically; table statement overbroad** | Change outside π's visitation: Δψ = 0 bitwise on visited states; law-preserving change of p_j: max\|Δψ_v\| = 1.8e-15; magnitudes decay ≈ γ^d (1.85 → 0.36 over 6 levels) [EMP-ours, x3] |
| X3-A6 | Versions that never differ where the agent acts are, for that agent, the same mechanism | — | — | hr | **modelling choice, not a theorem** | RI Cor R1.4: merging is forced (TV = 0) but produces irreducible error when later queries leave the visited support |
| X3-T3 corollary | "A never-seen combination is identified as easily as a seen one" | A1 factorisation, per-variable windows | VFML | hr | **correct** | Per-variable union bound, Σ_j(M_j − 1) terms |

## 4. H1 — high-dimensional analytic memory (`proposals/H1/PROPOSAL.md`, FINAL, §0–§3; theory identical to the 13:10 draft except numbers)

| id | faithful restatement | assumptions (explicit; *hidden*) | function class | scope | verdict | counterexample / corrected statement |
|---|---|---|---|---|---|---|
| H1-T1 | W* depends on the history only through (S, B): exact learners reproduce joint ridge; exactness gives joint-optimality, not non-interference | λ > 0, fixed φ | ridge on fixed features | O, tol (≤ 5e-11) | **correct** | = FT Thm 4.1, RG Thm 3(a) |
| H1-T2(a) | (coords of S in V, B, n) is an exact state of K + Dm + 1 numbers; routed: K ≤ D(b+1)/2; arrowhead bound | — | as stated | memory | **correct** | — |
| H1-T2(b) | Lemma: an exactly joint-equivalent learner (all histories, all one-sample continuations) has a state that determines (S, B) when V = Sym(D) or V is the block-diagonal algebra | exact equality; *λ known* | ridge | O, ex | **correct** | Checked: f'(z) = (f(z) + qy)/(1 + q) with q = zᵀA⁻¹z; slope q/(1+q) strictly increasing; inverse-closed unital subalgebra ⇒ A⁻¹ ∈ V. Complements X1 Thm 1 (different hypotheses: one-sample continuations instead of real weights) |
| H1-T2(c) | ≥ log₂ C(N+K−1, K−1) bits; for N ≥ K, Ω(D²); HybridExact attains min(N(d+m), D(D+1)/2 + Dm) reals, "optimal up to log/constant factors"; §0/H1.c: "exactness needs Θ(min(Nd, D²)) state" | Lemma (b) | dense RFF | memory | **counting bound correct; "optimal up to log/constant" overbroad; Θ(min(Nd, D²)) a gap in proof** | For N ≪ K the proven bound is N log₂(1 + (K−1)/N) *bits* (20 bits at N = 5, K = 78), while the upper bound is N(d+m) *reals*: ratio ≈ 64(d+m)/log₂K, not a constant. A lower bound of min(Nd, K) reals follows by invariance of domain *if* the state map is continuous and (x_1..x_N) ↦ S is a generic immersion; measured Jacobian rank = min(Nd, K) for N = 2…40, d = 3, D = 12 [EMP-ours, h1]. Corrected §7.10 |
| H1-T2(d) | Sparsity alone does not break the wall; block routing keeps V block-diagonal; WTA growth o(D²)? [HYP] | — | sparse codes | memory | **correct (HYP part labelled)** | — |
| H1-T3(a) | Rank bound: exact retrieval of arbitrary values needs N ≤ r ≤ D; capacity is one stored real per trainable readout parameter | exact retrieval of *arbitrary real* values; linear readout | fixed features | S, ex | **correct; H1.d gloss overbroad for decisions** | For sign/argmax retention a linear readout with D weights realises ~2D random labels (Cover regime; 1.5D in 10/10 seeds, check h2 (c)) |
| H1-T3(b) | min_W‖ZW − Y‖² ∼ s²χ²_{(N−r)m}; mean error s²(1 − r/N); per-fact ε-retention collapses at N = D (0.26 at 1.1D, 0.11 at 2D) | iid Gaussian targets independent of keys; λ → 0; near-uniform leverage | fixed features | S | **correct** | Arithmetic re-derived (√0.11 → 0.26; √0.02 → 0.11) |
| H1-T3(c) | Routed blocks: E e = s² Σ_j E(n_j − b)_+/N; ε-capacity < D by a balls-in-bins margin | Poisson loads | routed | S | **correct** | — |
| H1-T3(d) | Retrievable content ≤ r m ≤ D m reals (≤ pDm bits); S carries D²/2 non-retrievable numbers | retrieval through W | ridge | — | **correct** | — |
| H1-T3(e) | WTA sparsity lowers rank/capacity at fixed D | — | WTA | — | **empirical (EMP), not a theorem** | — |
| H1-T4 | Δ_i = z_iᵀA⁻¹z_n/(1 + z_nᵀA⁻¹z_n)·e_n; (i) zero across routed blocks, bitwise in code; (ii) disjoint supports ≠ zero interference; (iii) below capacity \|Δ_i\| = O(λ\|e_n\|/‖z_⊥‖²) | λ > 0 | ridge | S, ex/bit | **correct** | (iii) checked: A commutes with P_R, z_iᵀA⁻¹z_⊥ = 0 |
| H1-T4(iv) | At saturation Δ_i → z_iᵀ(ZᵀZ)⁺z_n/(z_nᵀ(ZᵀZ)⁺z_n)·e_n = O(1) | λ → 0, z_⊥ = 0 | ridge | S | **wrong (formula)** | Missing "1 +": correct limit z_iᵀ(ZᵀZ)⁺z_n/(1 + z_nᵀ(ZᵀZ)⁺z_n)·e_n. Stated formula / exact = 1.1, 1.9, 8.3, 85 at N = 60, 100, 500, 5000 (D = 50); corrected matches to ≤ 2.6e-11 [EMP-ours, h1]. For isotropic features \|Δ_i\| ≈ (√D/N)\|e_n\| at N ≫ D. §0 (iii) "~1e-2 per new fact" is an EMP value at the measured N, not a law |
| H1-T5 | FD sketch: A ≼ A' ≼ A + δI; ‖W' − W*‖ ≤ δ‖B‖/(λ(λ+δ)); exact characterisation inside/outside the sketch | FD bound [THM-src as cited] | ridge | O | **correct** | Proof checked |
| H1-T6 | ‖W_t − W*‖_F ≤ ‖R_t‖_F/λ_min(A); per query bound | S stored exactly | ridge | O | **correct** | The residual's own rounding (≈ u‖A‖‖W_t‖) is not included |
| H1-T7 | In the routed memory, a block receiving no write gives bit-identical predictions for every input routed to it, given same binary/BLAS/threads/ISA/batching and no corruption: "probability that learning changes a protected prediction is 0" | frozen data-independent LSH router; listed numerics | routed block memory | R (all inputs routed to protected blocks), bit, fr | **correct** | Region guarantee. Price: protected cells reject data; regimes that share a cell are unresolvable (RI Thm R1) |
| H1-T8 | RFF Gram → kernel at O(D^{-1/2}); the exact learner converges to kernel ridge; "D is an approximation parameter, not a capacity-for-generalisation parameter" | RFF of a fixed shift-invariant kernel [THM-src as cited] | RFF | D | **correct for RFF; overbroad if read for fixed features in general** | H1's own E4 (tensor-product map beats D = ∞) is the counterexample to the general reading |

## 5. H2 — Protected Slot Memory (`proposals/H2/PROPOSAL.md` §1–§3)

| id | faithful restatement | assumptions (explicit; *hidden*) | function class | scope | verdict | counterexample / corrected statement |
|---|---|---|---|---|---|---|
| H2-Thm1 | Under OC1–OC5 a probe protected at epoch v satisfies R(p; Θ_t) ≡ R(p; Θ_v) bitwise for all t ≥ v and every sequence of U1–U3 | OC1–OC5; *U1 in `bitwise` mode* (only in "What the theorem does NOT give") | slot memory | S (registered probes), bit, fr | **correct** | Proof steps 1–5 checked against `slotmem.py` (`_forward`, `closes`, `_write`, `_protect`). Instance of RG Thm 1 + `where`-gating. The statement should name `mode="bitwise"` |
| H2-Cor1(i) | Any x whose gate closes before the newest bank is frozen | — | slot memory | R, bit | **correct** | — |
| H2-Cor1(ii) | Any x that reads the newest bank with F_newest(x) ⊆ L_newest is frozen "from now on" (`certified()`) | gate type unstated | slot memory | R, bit | **wrong for `gate="sig"` (default) with growth; correct for `mask`, `sigwm`, or without growth** | H2's own learner: 247/271 such certified inputs with unregistered footprints changed after seal + growth + writes (max \|Δ\| 3.67); `mask`: 0/5060 [EMP-ours, h2 (a)]. Corrected §7.7 |
| H2-Cor2 | Unmentioned state (free values of the newest bank, new banks) changes freely | — | — | — | **correct** | — |
| H2-Prop2 | In bitwise mode with λ → 0 a fact is writable exactly iff its newest-bank footprint has an unlocked slot with non-zero weight | single fact | slot memory | S | **correct (minor)** | Facts already predicted need no free slot; several facts sharing the only free slot in one batch conflict |
| H2-Prop3 | Under (A1) uniform independent footprints, ρ = 1 − (1 − m/N)^M, D(M) = ∫(1 − ρ^m), D_∞ = (N/m)H_m | A1 (false for product keys, stated); expectation-level | slot memory | S | **correct** | ∫₀^∞(1 − (1 − e^{−u})^m)du = H_m (expected max of m Exp(1)); simulation 0.518/0.327/0.341 vs 0.521/0.340/0.340 [EMP-ours, h2 (b)] |
| H2-capacity cor. | Every durable bit-protected fact not already predicted consumes a free slot ⇒ D ≤ N per bank; "the number of possible latent codes is irrelevant to durable capacity; capacity is set by exclusively owned parameters"; durable information ≤ N·out·64 bits | slot-granular locks, write masking | slot memory | S | **correct for H2's write-mask scheme; general claim overbroad** | (a) exact real-arithmetic protection with *shared* slots stores N facts per bank (1.00N vs 0.34N exclusive at m = 8; protected-output error ≤ 1.7e-13, tolerance not bitwise); (b) decisions: 1.5N random labels on N weights in 10/10 seeds; (c) bit-granular locks store 64 binary facts per float64 slot (construction) [EMP-ours, h2 (b,c)]. The bits bound omits lock bitmaps and 64-bit signatures per protected probe. Corrected §7.8 |
| H2-nullspace | Null-space mode is exact only in real arithmetic and buys only 1–4% more durable facts | 1-hop footprint-restricted constraints | slot memory | S, tol | **correct (as an empirical statement about the 1-hop variant)** | The global variant reaches N (check h2 (b)), as H2 itself notes [PLANNED] |

## 6. H3 — exact null-space hierarchical learning + keyed superposition (`proposals/H3/PROPOSAL.md` §1–§2)

| id | faithful restatement | assumptions (explicit; *hidden*) | function class | scope | verdict | counterexample / corrected statement |
|---|---|---|---|---|---|---|
| H3-A1 | If every site displacement annihilates its protected site inputs (computed at θ⁰), every intermediate value on every p ∈ P is unchanged | all other ops parameter-free per sample; all applications protected | DAG of linear sites | S, ex, nr (or projected router) | **correct** | = FT Thm 3.4, ICL E1, RG Thm 2(a) |
| H3-A1.1/1.2 | Sequences with any optimiser if the committed displacement is projected; compatibility list | as A1 | as A1 | S, ex | **correct** | — |
| H3-A2 | Raw-gradient projection fails for Adam, boundary moments, weight decay; counterexample u = (1,1)/√2, √v̂ = (1,2) ⇒ Δu = 1/(2√2) | — | — | S | **correct** | Arithmetic checked |
| H3-A3 (bound) | δ_l ≤ L_l(‖W'_l‖δ_{l−1} + ‖Δ_l‖ρ_{l−1}(x)); ‖f'(x) − f(x)‖ ≤ Σ_l(Π_{k>l}L_k‖W'_k‖)L_l‖Δ_l‖ρ_{l−1}(x) | Lipschitz activations | feed-forward | per input, ex | **correct** | Recursion re-derived (Δ_l ĥ = Δ_l(I − Π)ĥ) |
| H3-A3 (duality) | "A new input whose site inputs lie nearly in the protected span can be changed only by a large ‖Δ‖, which disturbs old test inputs with the same residual" | — | — | D | **gap in proof** | An upper bound cannot imply disturbance. Corrected (§7.5, [THM-ours]): E_old‖Δr(x)‖² ≥ ‖Δr_new‖²/(r_newᵀΣ⁺r_new) if r_new ∈ range Σ; otherwise a Δ changes x_new with zero mean-square effect on old inputs. Verified: min ratio 23.9 ≥ 1 over 200 random Δ, tight Δ ratio 1.0000, escape case 1e-31 [EMP-ours, h3]; R2-ROUTE's orthogonal/aligned cases (disturbance 1e-14 vs 6.0 = A3 bound) agree (`R2-ROUTE_on_H3_duality`) |
| H3-A4 | A dense site freezes iff span U_s is full; general position ⇒ at \|U_s\| ≥ d_s + 1; "depth and parameter count do not raise the number of exactly protectable samples"; experts multiply capacity | exact *layer-wise, all-activation* protection; general position | dense MLP sites | S, ex | **correct for that protection scheme; title overbroad** | Exceeded by ReLU polyhedral protection (ICL E4), output-only/manifold constraints (FT Thm 2.7, H3's own A7 remark), silent ReLU growth (row A7), sparse codes not in general position |
| H3-A5(a,b) | (a) dense projection is tolerance-exact, not bitwise; (b) slot (axis-aligned) protection is bitwise | Lemma Z conditions (finite weights, value-independent order, sign of zero) | k-sparse sites | S, tol / bit | **correct** | = RG Thm 2(d,e) |
| H3-A5(cap) | Slot capacity ≈ D/k protected inputs with random supports (each new input keeps k·e^{−nk/D} free columns) | random supports | k-sparse sites | S | **wrong (constant)** | Protected random k-supports until a typical new input has < 1 free column: 86.8 / 354.6 / 133.4 vs D/k = 32 / 128 / 32 and (D/k)ln k = 88.7 / 354.9 / 133.1 [EMP-ours, h3]; H3's own expression k·e^{−nk/D} = 1 gives n = (D/k)ln k; same law as H2 Prop 3 ((D/k)H_k) |
| H3-A6 | Evolve-and-repair: head re-solve with probe constraints is exact at every commit if H_P has full row rank (n_P ≤ d_head + 1) | stated | head + free body | S at commits, ex | **correct** | — |
| H3-A7 | Zero-outgoing-weight growth preserves outputs; the basis stays valid only if h_new(p) = 0 ∀p ("silent birth", incoming weights in the annihilator), "impossible precisely when the protected span is full"; each unit raises nullity by one, rank unchanged; exact protection of n > w+1 samples needs ≥ n − (w+1) units: growth linear in protected count | — | MLP with ReLU / k-WTA (H3's nets) | S | **wrong for ReLU / k-WTA; correct for σ with σ⁻¹(0) = {0}** | ReLU silence is an inequality: a unit with v·p + c ≤ 0 on all protected inputs exists with a full span (rank 3 = d0+1) and is active on any input outside their convex hull; new target fitted exactly, protected outputs bitwise identical; next-site nullity 1 → 2 with rank unchanged [EMP-ours, h3]. "Rank unchanged" fails for non-silent units at saturation (rank rises, nullity stays 0). Growth is per novel region/input (≤ 2d+1 units per point, ICL Q3.4), not per protected sample |
| H3-B1 | Rademacher keys independent of models and query: E ε = 0, E ε² = Σ_{s≠k}Σ_i w²_{s,i}x²_i, Hoeffding tail; flip bound; coherence remark; 12-nines K_max ≈ D/240 | keys independent of stored models and query; *probability over key draws* | keyed superposition | per query, probabilistic | **correct under its independence hypothesis** | When models are trained *through* the key-bound weights (PSP-style training) w_s depends on the other keys and the computation does not apply as stated. "12 nines" is a statement about the fraction of key draws, not a certified per-query invariant (fixed keys make the outcome deterministic) |
| H3-B2 | (a) diagonal keys interference-free for all x and models iff disjoint supports; (b) linear binding: arbitrary targets storable iff bound subspaces independent ⇒ Σ r_s ≤ D; "keys never add capacity" | exact, arbitrary targets, linear shared readout | keyed linear | S, ex | **correct** | Proof checked (injectivity needed and used) |
| H3-C1 | End-to-end probe retention ≥ (computation retention = 1) × P(route correct); the router is not protected | — | keyed models | D, hr/or | **correct** | P(route correct) is bounded above by RI Thm R1/Q3 when contexts are hard to tell apart |

---------------------------------------------------------------------------------------------------------------------

## 7. Corrected statements and new results (proofs)

### 7.1 Finite exact additive states for networks with trainable hidden layers (corrects X1 Cor 2) [THM-ours]
**Proposition.** Let h(x; a, W, c) = Σ_{j≤H} a_j σ(w_jᵀx + c_j) with σ a polynomial of degree p and x ∈ ℝ^d. Then h has
separation rank ≤ M = C(d+p, p): h(x;θ) = Σ_{|α|≤p} x^α g_α(θ). Hence the squared-loss objective of **all** parameters
(a, W, c) is an exact function of A = Σ φφᵀ, b = Σ φy, Σy² with φ(x) = (x^α)_{|α|≤p} (state ≤ M(M+1)/2 + M + 1 numbers,
order-invariant, mergeable), and any training procedure that only evaluates the joint objective and its derivatives
(gradient descent, Adam, Newton) produces identical iterates from the statistics and from the raw data.
*Proof.* Expand σ(w·x + c) by the multinomial theorem; collect monomials. The objective is Σ y² − 2bᵀg(θ) + g(θ)ᵀAg(θ)
(X1 Cor 1). Iterates are functions of the objective. ∎ Verified for p = 2, d = 4 (§1 row X1-Cor2).
*Scalar-input, bias-free ReLU*: relu(vx) = relu(v)·x⁺ + relu(−v)·x⁻, separation rank 2.
*Necessity sketch (with biases, continuous σ).* The span over (w, c) of x ↦ σ(wx + c) is translation- and
dilation-invariant; a finite-dimensional translation-invariant space of continuous functions consists of exponential
polynomials (classical lemma, not re-sourced here); dilation invariance forces all exponents to 0, i.e. polynomials.
So for one-hidden-layer nets with biases: **finite exact additive state ⇔ polynomial activation** (necessity: sketch).
*Approximate version* [EMP-ours]: analytic activations have rapidly decaying loss-span spectra on bounded domains
(tanh ε-rank 22–91 at ε = 1e-3…1e-12), so ε-approximate additive states of moderate size exist; the exact dichotomy of
X1 Thm 1 is not a statement about approximate continual learning.

### 7.2 What bounded additive exactness forces, correctly (corrects X2 §0/Q2; extends X1 Thm 1) [THM-ours]
(a) **Conditional log-linear models.** Let p(y|x;θ) = h(x,y) exp(θᵀT(x,y) − A(θ;x)). A finite objective-exact
real-linear additive state (X1's sense, real non-negative weights) exists iff span{A(·;x) : x ∈ 𝒳} is
finite-dimensional modulo affine functions of θ. *Proof.* ℓ(θ;x,y) = A(θ;x) − θᵀT(x,y) − log h; so span{ℓ} ⊆
span{A(·;x)} + linear + constants, and conversely A(·;x) = ℓ(·;x,y) + θᵀT(x,y) + const; apply X1 Thm 1. ∎
Instances: finite 𝒳 (CPTs, X2 A.2(b)) — finite; Gaussian linear model with known variance (A quadratic in θᵀφ(x)) —
finite; logistic / softmax / Poisson regression over infinitely many x — infinite (FT Prop 4.5; check x2 (b)).
Hence "log-linear in a fixed statistic" is **neither necessary** (part (b)) **nor sufficient** for a bounded continual
state; the operative condition is the finite span of the log-partition family.
(b) **Other monoids.** X2 A.1 allows any commutative monoid. Idempotent folds (max, min, intersection of intervals) give
bounded exact states for objectives that are not exponential families and violate PKD's support condition: Uniform(0, θ)
with (n, max y); realisable threshold version spaces with (max negative, min positive). PKD (as cited) concerns
real-valued sufficient statistics of i.i.d. families with θ-independent support; it does not constrain these.
(c) **What additive bounded exactness supports** (do not understate): all exponential families without covariates; the
Normal-Gamma / NIG regression statistic (n, ΣΦᵀΦ, ΣΦᵀy, Σy²) used by X2 and X3; multivariate Gaussians; losses
polynomial in θ over fixed features (e.g. (y − wᵀx)⁴ with 4th moments); polynomial-activation networks (§7.1); finite-
input conditional models; Bayesian model averages over finitely many such families (evidence is a function of each
member's statistics, X2 A.4). It does **not** support logistic/softmax with continuous covariates, Huber, hinge, or
networks with non-polynomial activations and trainable input weights (X1 Cor 2, tanh).

### 7.3 False-spawn control under frequentist well-specification (corrects X3 T4) [THM-ours]
Setting of X3 T4 with a fixed start u; true conditional densities p*_r (frequentist: p_{θ*}); version predictive
p^cur_r (given D_{<u}, y_{u:r−1}); fresh predictive q_r. M_t = Π_{r=u}^t q_r(y_r)/p^cur_r(y_r).
**Proposition.** Let M̃_t = Π q_r/p*_r and Reg_t = Σ_{r=u}^t log(p*_r(y_r)/p^cur_r(y_r)) (log-loss regret of the version's
sequential predictor against the truth on the window). For every ρ ≥ 0,
  P(sup_t M_t ≥ e^τ) ≤ e^{−(τ−ρ)} + P(sup_t Reg_t ≥ ρ).
For a Gaussian linear version with *known* noise variance σ², posterior N(m, σ²Λ⁻¹) at u and window Gram G_t,
  Reg_t ≤ ½ log det(I + Λ⁻¹G_t) + (θ* − m)ᵀΛ(θ* − m)/(2σ²)   (deterministic given the design),
so P(false spawn | D_{<u}) ≤ exp(−τ + ½ log det(I + Λ⁻¹G_T) + ‖θ* − m‖²_Λ/(2σ²)).
*Proof.* M̃ is a non-negative martingale under the truth (E[q_r/p*_r | F_{r−1}, x_r] = ∫q_r = 1); Ville gives
P(sup M̃ ≥ e^{τ−ρ}) ≤ e^{−(τ−ρ)}. log M_t = log M̃_t + Reg_t, so {sup log M ≥ τ} ⊆ {sup log M̃ ≥ τ − ρ} ∪ {sup Reg ≥ ρ}.
Regret bound: Donsker–Varadhan, log ∫p(y|θ)π(dθ) ≥ E_Q log p(y|θ) − KL(Q‖π) with Q = N(θ*, σ²(Λ + G)⁻¹); the trace
terms cancel, leaving the log-det and the Mahalanobis term. ∎
Reading: the e^{−τ} guarantee degrades exactly when the active version is fresh (small Λ, large log-det) or its posterior
mean is far from the truth in its own metric (unlucky early data, or a noise prior that is wrong — the regime of the
check, where the NIG variance prior is 4–64× too small). Under Bayesian well-specification the regret term averages out
and X3's original bound holds (check: 0/100,000). The NIG (unknown-variance) extension needs an additional variance-misfit
term, not derived here.

### 7.4 Identification with adaptively chosen windows (corrects X3 T3) [THM-ours]
For a fixed start s and any stopping end t, Ville applied to Z gives P(∃t: LR_{s:t} ≥ 1 ∧ Π_{r=s}^tβ_r ≤ e^{−η}) ≤ e^{−η}.
If the start is chosen from the data among S candidate starts, a union bound gives ≤ S·e^{−η}; with S ≈ N this is the
X3 T4-type factor N. Without it the probability can approach 1 (check: 0.55–0.97).

### 7.5 Plasticity–retention duality, correctly (corrects H3 A3 consequence) [THM-ours]
Linear site, residual map r(x) = (I − Π)u(x), old-task residual second moment Σ = E_old[r rᵀ], new input residual r_new.
**Proposition.** (i) If r_new ∈ range(Σ), every Δ satisfies E_old‖Δr(x)‖² ≥ ‖Δr_new‖²/(r_newᵀΣ⁺r_new), with equality for
Δ = v(Σ⁺r_new)ᵀ. (ii) If r_new ∉ range(Σ), there is Δ with Δr_new ≠ 0 and Δr(x) = 0 for E_old-almost every x.
*Proof.* (i) Δr_new = ΔΣ^{1/2}·Σ^{+1/2}r_new, Cauchy–Schwarz: ‖Δr_new‖² ≤ ‖ΔΣ^{1/2}‖_F²·r_newᵀΣ⁺r_new and
‖ΔΣ^{1/2}‖_F² = tr(ΔΣΔᵀ) = E_old‖Δr‖². (ii) Take Δ = v·eᵀ with e the component of r_new orthogonal to range Σ;
E_old(eᵀr)² = eᵀΣe = 0. ∎ So the duality is a **leverage** statement about the old task's input *distribution*: a new
input is unlearnable without old-task damage exactly to the extent it has small Mahalanobis leverage w.r.t. the old
residuals; protecting finitely many probes does not create it (H3 F2 is the distribution-level instance).

### 7.6 Silent growth for ReLU networks (corrects H3 A7) [THM-ours; FT Prop 2.9, ICL Q3.4]
For a ReLU unit with incoming weights (v, c) at a site with protected representations {h(p)}, relu(v·h(p) + c) = 0 ∀p
iff v·h(p) + c ≤ 0 ∀p — a set of half-spaces that is never empty (take v = 0, c < 0) and contains units active on x_new iff
h(x_new) ∉ conv{h(p)}; inside the hull, a compact-support gadget of ≤ 2d+1 ReLUs isolates any representation distinct
from all protected ones (ICL Q3.4). Silent units add exact zeros to the next site's protected inputs: nullity +1, rank
unchanged, and outputs on P are bitwise unchanged (RG Lemma Z). A7's statement holds for activations with σ(z) = 0 ⇔ z = 0.

### 7.7 H2 per-query certificate, corrected [THM-ours]
With growth, condition (ii) must also guarantee that x's gate closes in every later bank. Sufficient: `gate ∈ {mask, sigwm}`
(a fully locked footprint is fully written, so `sigwm` closes too), or `gate = sig` **and** sig(F_newest(x)) registered,
or no further growth. Otherwise the certificate is valid only until the newest bank is sealed. `certified()` should
implement this; "certified test fraction" numbers computed with `sig` + growth must be re-labelled.

### 7.8 Durable capacity, corrected (H2 capacity corollary; also H1 T3(a)/H1.d, H3 B2) [THM-ours]
For a persistent state of P real parameters read out linearly:
(a) exact retention of *generic real-valued* outputs: ≤ P/out facts (FT Prop 5.4; H1 T3(a); H3 B2) — achieved with shared
parameters (global null-space writes), not only with exclusive ownership; exclusivity (slot locks) costs a factor
H_m/m (≈ 0.34 at m = 8) in exchange for bitwise exactness;
(b) exact retention of *decisions* (sign/argmax): a linear unit realises ~2P random dichotomies (Cover regime; 1.5P
verified), so per-parameter capacity exceeds 1;
(c) exact retention of *b-bit* facts: ≤ (total persistent bits)/b (FT Thm 5.1), counting lock bitmaps, signature sets,
statistics and the ledger; finer-grained locks (bits instead of slots) approach this bound.
"Addressing patterns" do not add state, but they determine how close a scheme gets to (a)–(c).

### 7.9 X1 Prop 3 consequence, corrected
Exact admission of a new feature ψ without the raw history is possible iff ψ restricted to the history lies in the span of
features whose statistics were tracked (the current ledger, or a pre-declared reservoir/moment bank, FT Thm 7.5); silence
on the history is the special case of the zero function.

### 7.10 H1 storage lower bound in reals [THM-ours, conditional; EMP-ours for the condition]
If an exactly joint-equivalent learner's state is a continuous function of the history and the map
(x_1, …, x_N) ↦ S = Σφ(x_i)φ(x_i)ᵀ has Jacobian rank min(Nd, K) at some point, then the state needs ≥ min(Nd, K) real
coordinates. *Proof.* By H1 Lemma T2(b) the state determines S. At a point of rank Nd ≤ K the map is an immersion, hence
injective on a neighbourhood U ⊂ ℝ^{Nd}; the state map is then continuous and injective on U, and invariance of domain
forbids a continuous injection of an open subset of ℝ^{Nd} into ℝ^m, m < Nd. For Nd > K use rank K on a K-dimensional
slice. ∎ The rank condition was verified numerically for RFF (d = 3, D = 12, N = 2…40). This replaces "Θ(min(Nd, D²))" by a
proved conditional statement; the unconditional bound remains the counting bound in bits.

### 7.11 X3 T2 end-to-end, corrected
For a loss 0 ≤ ℓ ≤ L_max: loss = ℓ(m_v) on A and ≤ L_max on Aᶜ, so loss ≤ ℓ(m_v) + L_max·1_{Aᶜ} and
E[loss_{t2}] ≤ E[ℓ(m_v(x), y)] + L_max P(Aᶜ), the first term under the query law at t2 (equal to loss_{t1}(v) only if the
old context's query law is unchanged). No conditioning on A is needed.

---------------------------------------------------------------------------------------------------------------------

## 8. Cross-cutting findings and the theory part of Part 5 §10

**8.1 Scope map of all retention guarantees.** Objective level (O): X1 G1, X2 A.1, X3 T1, H1 T1 — "zero forgetting relative
to joint training on the same features/statistics", never a per-input statement (RG Thm 3(d)). Finite protected samples
(S): H2 Thm 1, H3 A1/A5/A6, FT Thm 3.4. Regions (R) — only through fixed structure: H1 T7 (inputs routed to protected
blocks), H2 Cor 1 (corrected §7.7), X2 A.5 (inputs not sharing a touched cell, fixed structure and context), X3 T2
(all inputs, *conditional on the assignment*). Distribution level (D): no proposal proves task-distribution retention
without a routing term; X3 T2 and H3 C1 reduce it to P(identification), which RI bounds below. Bitwise guarantees: H2
Thm 1, H1 T7, H3 A5(b), X2 integer counts (each under a pinned numerical environment, RG R6); tolerance: X1 (≤ 7.6e-10),
H3 dense projection (~1e-14), H2 null-space mode, X3 T1 (3e-15).

**8.2 Theory answers to Part 5 §10 (mathematical vs numerical vs privileged).**

| | what is preserved (mathematically) | numerical status | relies on privileged routing? |
|---|---|---|---|
| X1 | joint ridge objective on the current ledger (O) | tolerance (FP sums, CG) | no (fixed tiling); regimes sharing inputs are averaged (RI R1) |
| X2 | joint CPT-BMA posterior (O) for the static fold; locality for untouched cells (R) | bitwise for counts; float evidence caches order-dependent in the last bits | no; the fork layer is history-conditioned and order-dependent (row X2-A.1 Cor) |
| X3 | each version's posterior (O); assignment-conditional predictor (R) | tolerance; T4 needs §7.3 | identification is history-conditioned (hr); end-to-end needs P(Aᶜ) small, impossible when versions are indistinguishable (RI) |
| H1 | joint ridge (O); routed protected blocks (R) | dense: tolerance; routed: bitwise | no (fixed LSH); routing destroys sharing (H1 E4) |
| H2 | registered probes (S), certified inputs (R, §7.7) | bitwise under OC1–OC5 | no (fixed product keys) |
| H3 | protected probes (S) | dense: tolerance; slot: bitwise | keyed variants need the context at test time: `oracle` (or) vs `ridge` (hr); C1 + RI bound the gap |

**8.3 Recurring pattern.** Five of the eight "wrong" verdicts are *scope transfers*: a result proved for one class
(quadratic losses, PKD's i.i.d. real-statistic setting, the `mask` gate, Bayesian well-specification, activations with
σ⁻¹(0) = {0}) stated for a larger one (X1 F7, X2 §0/Q2, H2 Cor 1(ii), X3 T4, H3 A7); two are arithmetic/constant errors
(H1 T4(iv), H3 A5) and one an incomplete exhaustive list (X2 Q3). Three of the six gaps are *quantifier or conditioning*
issues (fixed vs adaptive windows, X3 T3; conditioning on the routing event, X3 T2; counting vs continuous state, H1 T2(c)). Recommendation for Round 3/4 [HYP]: every guarantee in a synthesis design carries the four scope codes of this
review (domain S/R/D/O, arithmetic, routing, function class) in its statement.

---------------------------------------------------------------------------------------------------------------------

## 9. Executable checks (all `reviews/R2/checks/`, run from the research root, `taskset -c 51`, 1 thread)

| script | tests | result (outputs in `.out` and `.json`) |
|---|---|---|
| `THEORY-R2_x1_additive_scope.py` | X1 Cor 2, F7, Thm 1 hypotheses, ε-rank | quadratic net exact (GD diff 2.6e-15, hidden layer moved 1.76); rank 8 / 4 saturated vs growing; non-quadratic finite losses ≤ 3.5e-15; power sums 2.9e-16; tanh ε-rank 22–91 (θ scale 1), 52–251 (scale 5) |
| `THEORY-R2_x2_monoid_pkd.py` | X2 §0/Q2 PKD use, A.1 Cor | max-monoid exact (0 mismatches); logistic MLEs 0.28 apart with identical (n, Σyx); ForkLACE 2 vs 2/3/4 contexts, prediction diff 0.51–0.93 |
| `THEORY-R2_x3_spawn_window_sf.py` | X3 T4, T3, T8 | T4 frequentist up to 2.6× (τ ≤ 3) and 16–11,800× (τ = 10); Bayesian ≤ 0.45× and 0/100,000; T3 adaptive 0.55–0.97 vs 0.05–0.14; T8 Δψ = 0 bitwise / 1.8e-15 / γ^d decay |
| `THEORY-R2_h2_certificate_capacity.py` | H2 Cor 1(ii), capacity corollary | sig gate 247/271 changed, mask 0/5060; shared 1.00N vs exclusive 0.33–0.52N; Cover 1.5N 10/10 |
| `THEORY-R2_h3_growth_duality.py` | H3 A7, A3, A5 | silent ReLU unit bitwise with full span; duality bound min ratio 23.9, tight 1.0000, escape 1e-31; capacity (D/k) ln k |
| `THEORY-R2_h1_interference_storage.py` | H1 T4(iv), T2(c) | stated limit off by 1.1–85×, corrected ≤ 2.6e-11; Jacobian rank = min(Nd, K) |
| `THEORY-R2_routing_bounds.py` | RI R1, Q2–Q5 | negative control: honest sums 0.97–1.02 (95% CIs include 1), leaks 0.00 flagged; exact Bayes error between BH/Bhattacharyya lower and Chernoff upper bounds in all 10 cases; Fano ordered; CUSUM respects the change-detection bound |

Proposed KB entries: `reviews/R2/THEORY-R2_KB_ENTRIES.md`.
