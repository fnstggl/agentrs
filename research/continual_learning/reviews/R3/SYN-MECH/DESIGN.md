# SYN-MECH — a mechanism-first world model for an acting agent: the Versioned Mechanism World Model (VMWM)

Round 3 synthesis design (session 2, 2026-12-08). Team SYN-MECH; CPU 53, 1 thread. Brief: `reviews/R3/BRIEF.md`.
Status: **design + pre-registered predictions**. One feasibility check on a synthetic single-variable world (not a
benchmark family; §5.8-§5.10, `checks/`) was run AFTER §5 was written. Its result: 4 of 6 change-core predictions
supported on held-out seeds, P-CD-5 refuted (detection delay 6-8 steps, not ≤ 5), and P-CD-6 partially refuted
(dev seed). Nothing here is a benchmark result.

Tags as in `README.md`: [PR] [PP] [THM-src] [THM-ours] [EMP-src] [EMP-ours] [CODE file:line@commit] [HYP] [PLANNED].
Where a number comes from another team's file it is tagged with that team (e.g. [EMP-ours: R2-ROUTE]). Every guarantee
carries the four THEORY-R2 scope codes: domain (S samples / R region / D distribution / O objective), arithmetic
(ex / tol / bit), routing (nr / fr / hr / or), function class.

---------------------------------------------------------------------------------------------------------------------

## 0. Thesis and what changes relative to X3

**Thesis.** An acting agent should accumulate *mechanisms*, i.e. local conditional laws `s'_j = f(parents_j, a,
context, noise)`, not tasks, policies or a monolithic world model. Policies and values are caches recomputed by
planning (X3 T8, D-X3-2). The design problem is not "protect a network". It is **to infer which mechanism is acting,
online and without labels, when the observation model is wrong in ways the agent has not been told about**:
heavy tails, changed sensor noise, drift, misspecified function classes, confounding, delays, and many variables.
Protection is secondary. It is applied only where it is cheap: copy-on-write sealing of idle mature templates, checked
by closure digests.

**Starting point.** Round 2 established five things about X3 (VFML).
- [EMP-ours: R2-CAUSAL, R2-ROUTE, REPRO-2] Parents are really discovered within the given search space (18/18 and 21/27
  MAP sets correct). Exact recurrence is re-identified in about 1 step and abrupt change detected in about 2.
- The headline retention, composition and planning numbers used an evaluator-made, context-pure 30-transition
  window. Online they are lower: planning 0.58-0.85 against 0.84-0.97, and 0.814 [0.694, 0.935] over 5 seeds. Mixed
  batches give 1.3% all-variable-correct, and the first 5 steps after a switch 0.44.
- T4 (false spawns) holds only under Bayesian well-specification [THEORY-R2 §7.3]. The failures:
  - Student-t noise gives 20 spawns in 8 runs [R2-ROUTE O6];
  - a noise-scale jump spawns a duplicate version in 3/3 seeds [R2-CAUSAL §3.3];
  - drift is versioned as a chain of 2-4 versions with 3-10x the tracking error of forgetting RLS;
  - a misspecified world gives 317 switches in 10^4 steps of a world that never changes.
- "Causal" holds only by world construction. A hidden common cause plus a state-feedback behaviour policy gives 2-3/6
  spurious parents and do-R² 0.14-0.21 below predictive R² [R2-CAUSAL §3.2].
- Cost is ~J^2.6-3.4 per step in the number of variables, and storage Θ(J^k F²) per version [R2-ROUTE §4.5].

X2's lessons come from R2-CAUSAL_on_X2 and R2-CAP_on_X2:
- memoryless per-block forks against an empty model;
- reliability changes read as mechanisms;
- greedy promotion that cannot reach synergy;
- order-dependent partitions;
- candidate statistics that outgrow the raw data.

**What VMWM keeps from X3.** Per-variable (factored) latent causes; exact conjugate evidence (weighted NIG); BMA over
parent sets; change-point-aware decisions; time-uniform (e-value / Ville) spawn control; archived merges; planning
through the composed model.

**What VMWM changes (each answers a named Round-2 failure):**

| # | change | Round-2 failure it targets |
|---|---|---|
| C1 | **No windows anywhere.** A per-variable forward filter (sticky HMM over versions × reliability × drift) is the only routing state during learning and acting. Queries are routed per example from the filtered prior, the query's own cue and any history the query carries. Prediction is the posterior mixture | O1/O2 of R2-ROUTE (oracle windows, straddling, mixed batches); THEORY-R2 §7.4 (adaptive windows) |
| C2 | **Widen the null, do not raise the threshold.** A new version must beat a null *class*: every known version × a reliability (noise-scale) state × a drift tracker × a re-estimated-variance hypothesis from the same start. All of these use a contaminated (bounded-influence) likelihood with an online-selected tempering exponent | T4 failure modes: heavy tails, noise jumps, drift chains, misspecification churn (R2-ROUTE O6; R2-CAUSAL §3.3; Q-X3-1, Q-X3-3, Q-R2ROUTE-3) |
| C3 | **Hierarchical prior for "new"** (empirical Bayes over existing templates) plus a **split / unmerge repair path** in the sleep phase (run-level 2-clustering, cross-fitted, exact re-assignment by retraction from the evidence log) | O3/O4 of R2-ROUTE (incorrect reuse via switch; merges not reversible); D-R2ROUTE-2 |
| C4 | **Templates shared across variables**: a mechanism is a function of role-ordered arguments, bound to each variable by a learned binding. Shared templates arise only by cross-variable Bayes merges with role alignment | E-B4 / E-B9 novel-slot transfer, where monolithic learners score below 0 [EMP-ours: BENCH calibration]; X2 O1 ("no notion of one mechanism shared by several outputs") |
| C5 | **Screened candidate-parent pools** (L candidates per variable), young → compiled versions: exact BMA only over subsets of the pool. Cost becomes linear in J | R2-ROUTE O7 (J^2.6-3.4) |
| C6 | **Feature growth per template** with exact archival backfill (RES-G AdmissionTransaction) on copy-on-write children | misspecification-driven fragmentation (36 modules for 17 mechanisms with a weak prior); E-B7 |
| C7 | **Honest identification.** The planner needs `P(o' \| history, a)`, which is policy-invariant under sequential ignorability (G7). Every structural edge is labelled do-identified / invariance-supported / predictive-only, with interventional statistics kept separately | R2-CAUSAL O1/O2 (causal only by construction); Q-R2CAUSAL-4 |
| C8 | **Planning with calibrated uncertainty** at identical model-row budgets: particle CEM over version × weight posteriors, a risk adjustment, and an identification bonus when versions disagree on the plan's support | R2-ROUTE O5 (confidently wrong on indistinguishable windows; T6 off-support) |

**Claims in this document.** Every performance number below is a prediction [HYP]. The §2 guarantees are restatements
of proved results with corrected scope [THM-src / THM-ours: THEORY-R2], or new short results proved in Appendix A
[THM-ours]. None of them is a guarantee of distribution-level retention without a routing term: none can be, by
ROUTING_IMPOSSIBILITY Thm R1.

---------------------------------------------------------------------------------------------------------------------

## 1. Architecture

### 1.1 Setting: what the learner receives, and the assumptions it makes

**Receives (public):**
- observations o_t;
- its own actions a_t;
- outcomes (next observations or supervised targets y);
- objectives / reward functions at decision time;
- the **public layout** of the observation: which columns form variables or blocks, which columns are cues or codes,
  and which are embedded history pairs. This is declared by the benchmark (`public_info["x_layout"]` in E-B4 and
  E-B10), never inferred from private data;
- episode starts in RL (a reset is a public event);
- the declared **query mode** of an evaluation: `current` (queries are about the present environment, as in E-B6
  prequential evaluation) or `independent` (each query is its own context, as in E-B4/E-B9 capability splits). This
  follows RES-F's `query_mode`.

**Never receives:**
- task ids or boundaries. `end_task()` is a no-op; a negative control verifies that state digests are identical with
  and without `end_task` calls;
- mechanism identities, seeds or parent sets (except at E-B10 L1/L2, where the benchmark declares them and the
  levels are labelled privileged);
- context-pure batches, identification windows, or evaluation targets.

**Assumptions (each named so its failure can be tested):**
- **S1 factorisation given.** The variables are given; discovering them is out of scope (X3 F13). This is also the
  main CAM risk (§7).
- **S2 piecewise-stationary latent versions, plus slow drift and reliability episodes**, per variable. Switches may
  be correlated across variables.
- **S3 bounded in-degree k** over a screened pool, with self and actions always candidate inputs. Synergistic parents
  that are invisible to pairwise screening are *not* assumed discoverable (§2.3, honest failure).
- **S4 sequential ignorability** of the agent's own actions: actions depend only on the observable history and
  independent randomness (G7).
- **S5 positivity / overlap** for planning: plans are trusted only where the template's epistemic variance is small.
- **S6 approximate well-specification** of each template's predictive. Needed only for the *bounds*; the
  null-widening and self-calibration (§1.5, §1.8) are what make the decisions robust when it fails.

### 1.2 Persistent state (everything that survives a restart)

| object | content | lifecycle |
|---|---|---|
| **Template** τ_k | role signature (self role, ordered argument roles with types: state / action / lagged / cue); versioned feature stack Φ_k = [φ^(0), φ^(1), …] (RES-G `FeatureFamily` entries, immutable once admitted); weighted NIG statistics (G, h, yy, n) on Φ_k via `clr.components.LinearEvidence` (evidence ids, retraction, merge); interventional-only copy of the statistics (only for evidence tagged do / exogenously randomised); context-emission statistics (Gaussian over the cue/code columns of committed evidence); input-support statistics (mean and diagonal of Φ_k, plus the leverage φᵀΛ⁻¹φ); provenance (evidence-id runs); state = young / compiled / sealed; digest when sealed | created by spawn (young, local to one variable); compiled when its parent-set posterior concentrates; shared across variables after a cross-variable merge; sealed when idle and mature; revised only through copy-on-write children |
| **Young version** (j, v) | for each candidate parent set P in variable j's pool (|P| ≤ k): NIG statistics on φ_P (as X3) | compiled into a template (stats pruned to the MAP binding, `LinearEvidence.pruned`, exact for the reduced model) once P(MAP set) ≥ 0.95 and n ≥ n_c |
| **Variable model** V_j | candidate pool C_j (L inputs) and screening statistics; binding(s) of each version: template id + ordered argument tuple; filter state (posterior over versions ∪ nascent × reliability state × drift flag); hazard statistics (Beta counts of own switches, co-switch counts with other variables); pending buffer (fixed-lag W); drift tracker (when active) | filter and pending buffer are small but persisted, so a restart mid-stream is bitwise (E-B11) |
| **Population prior** per role signature | mean and covariance of the template posterior means (empirical Bayes); used as the prior of "new" and of nascent candidates | updated at sleep |
| **Evidence log** | append-only raw public events with ids and tags (do / dithered / passive; episode start). Mode A: full log. Mode C: per-template reservoir of R_res events + digests of the rest | needed for exact backfill, split/unmerge, binding alignment and self-calibration; counted in E-B12 |
| **Archive** | statistics of merged-away / split-away / superseded parents; the merge-split log | reversible repair; counted |
| **Hyper-parameters** | α (weight prior), reliability grid, ε, q_out scale, tempering grid, hazards, τ's, W, L, k, sleep period | fixed before sealed runs, tuned on dev seeds only (§6) |

### 1.3 Forward computation (one variable j, one hypothesis)

Template τ with features φ = Φ_τ(bind_j(o, a)), posterior Λ = αI + G, m = Λ⁻¹h, a_n = a_0 + n/2,
b_n = b_0 + (yy − hᵀm)/2. Under reliability state ρ (a noise-scale multiplier) the predictive is a Student-t with
mean φᵀm, scale² ρ²(b_n/a_n)(1 + φᵀΛ⁻¹φ/ρ²·κ) (κ = 1: the epistemic term is not inflated by sensor noise) and
2a_n degrees of freedom.

The **robust decision likelihood** used by every routing, spawn, merge and split decision (never by the statistics
themselves) is:

  ℓ̃_h(y) = η · log[(1 − ε)·t_h(y) + ε·q_out(y)],   q_out = a broad Student-t₁ (scale 10 × the variable's pooled residual scale).

- q_out is *shared by all hypotheses*. A single observation therefore cannot move a likelihood ratio by more than
  log(1 + (1−ε)·sup(t/q_out)/ε): this gives **bounded influence per observation** [THM-ours, App. A.2]. An
  outlier far from every hypothesis contributes ≈ 0.
- η ∈ {1, 0.7, 0.5} is selected online by prequential log score on the learner's own stream. This is a SafeBayes-type
  learning rate (Grünwald & van Ommen, arXiv 1412.3730 [PP, fetched]). The β-divergence BOCPD of Knoblauch, Jewson &
  Damoulas (NeurIPS 2018, arXiv 1806.02261 [PR, fetched]) is the closest published robust change-point method and is
  a planned alternative arm (§6).

**Prediction** for a query is the mixture Σ_h p(h | query) · E_h[y], i.e. the MMSE prediction, which is optimal for the
R² scoring of the evaluator. The variance is the mixture variance. **Composition:** the joint next-state prediction is
the product over variables, so any combination of known versions is predicted, including combinations never seen
together (X3 T3 corollary [THM-ours: X3, checked by THEORY-R2]).

### 1.4 Online latent-cause inference without windows

Per variable j, in parallel:

1. **Filter.** The state space is H_j = {(v, ρ, d)}: v ∈ known versions of j, ρ ∈ reliability grid
   {1, √2, 2, 2√2, 4, 8}, d ∈ {stationary, drift}. Transitions are sticky:
   - stay with probability 1 − h_v;
   - switch to version v′ with probability h_v·π(v′), where π is a Dirichlet-smoothed usage prior;
   - reliability and drift flags have their own small hazards.

   The hazard h_v is learned from the variable's own detected switches (Beta posterior) and is boosted for Δ steps
   after another variable switched, in proportion to the learned co-switch rate. This is a soft joint-context prior:
   recurring *joint* contexts are re-identified faster, but unseen combinations are never excluded. The forward
   recursion uses ℓ̃. Cost: O(|H_j|) scalars per step on top of the predictive evaluations.
2. **Nascent candidates (change-point aware spawn).**
   - A candidate u starts when the robust standardised residual under the filter's predictive mixture exceeds a
     gate (|z| > 2.5 twice in 3 steps), or when every R steps pass with no candidate alive. At most R = 3 are alive.
   - Each candidate keeps four running joint log-likelihoods over y_{u:t}:
     - L_new(u): a fresh NIG-BMA version under the **population prior**;
     - L_rel(u): the active version's mean, with the noise variance re-estimated from residuals since u (conjugate
       inverse-gamma: the "same mechanism, changed sensor" hypothesis);
     - L_drift(u): a Kalman random-walk tracker started at u from the active version's posterior, with forgetting
       λ ∈ {0.98, 0.995};
     - L_null(u): the filter's predictive mixture.
   - **Spawn** when L_new(u) − log-mean-exp{L_null, L_rel, L_drift}(u) ≥ τ_new + log R_eff. R_eff is the number of
     candidate starts in the current calibration period. Only a confident contradiction that *no* mechanism-preserving
     explanation absorbs creates a version.
   - Candidates expire after W_max = 150 steps, or when L_new − L_null < −5.
   - Re-identifying a *known* version needs no threshold: it is the filter posterior.
3. **Reliability and drift episodes** are recognised when L_rel or L_drift beats L_null by τ_rel = τ_drift = τ_new + log R_eff.
   (Amended after CD-SUITE, §5.10 A1; the original text said 5 nats.)
   - In a reliability episode, commits carry weight 1/ρ̂² (exact weighted NIG), and the mean function is unchanged.
   - In a drift episode, the tracker supplies predictions and **commits are suspended** for that variable: the
     parent version stays untouched, so G2 keeps holding. At drift end (the tracker's state stops moving: e-value of
     "stationary since u′" against the tracker ≥ τ_rel), **one** version is spawned from the tracker's final segment
     if it beats the parent by τ_new; otherwise the parent is kept. One drift episode therefore yields at most one
     version.
4. **Commit (fixed-lag; young versions provisional and lag-free with retraction, §5.10 A2).** Transition t − W is
   committed to the MAP (v, ρ) of the filter at time t, only if that
   posterior mass is ≥ p_commit = 0.9. Ambiguous transitions stay in the log, uncommitted. This prevents
   contamination at switches; X3 used a lag for the same reason. A spawn commits the candidate's segment [u, t] to
   the new version and the earlier pending transitions to the old one.
5. **Single-example and mixed-batch queries** (no state change; the evaluator's purity probe must stay clean).
   The query posterior is

     p(v | q) ∝ prior_mode(v) · p_cue(κ_q | v) · Π_{(x,y) ∈ hist(q)} exp ℓ̃_v(y | x).

   - prior_mode = the filter's one-step-ahead prior in `current` mode, or the usage prior π in `independent` mode.
   - p_cue = the template's context-emission likelihood of the query's own cue/code columns.
   - hist(q) = history pairs embedded in the query (E-B5 "history", E-B10 L2/L4/L5).
   - An input-support term p(x | v) (the leverage of x under the template, normalised) is included only for
     templates whose input supports were found distinct at compile time; this is density routing in the sense of
     task prediction ≡ OOD detection (CONSOLIDATED_REVIEW M8). It serves E-B7.
   - Every query in a batch is routed independently; batch-mates are never pooled (RI §5.4).

### 1.5 The widened null (C2) in one paragraph

X3's spawn statistic compared "fresh" against "the active version as is". Every non-stationarity that is not a new
mechanism made the active version's sequential predictor lose log-loss against the truth, so the fresh model won:
- a noise jump ×3 costs ≈ 0.5(9 − 1 − ln 9) ≈ 2.9 nats per step against a Gaussian predictive calibrated to σ, which
  is enough to spawn within ~10-50 steps [THM-ours arithmetic; consistent with the 11-32 steps measured by R2-CAUSAL];
- drift and heavy tails do the same.

THEORY-R2 §7.3 makes this exact: P(false spawn) ≤ e^{−(τ−ρ)} + P(sup Reg ≥ ρ), where Reg is the log-loss regret of the
*null* predictor against the truth. VMWM therefore **puts the nuisance alternatives into the null**, so that Reg stays
O(log t) under them (App. A.2):
- reliability states and the re-estimated variance (1 parameter: regret ½log t);
- the drift tracker;
- contamination for outliers.

A fresh version must then win on the *mean function*. Doing so costs it the Occam / learning regret of its F weights,
≈ (F/2)·log n nats. With a √2 reliability grid the worst residual variance misfit is ≈ 0.034-0.07 nats per step, so a
pure noise episode would need thousands of steps before a fresh model could pay its Occam cost [THM-ours arithmetic,
§2 G5]. Abrupt mean changes of a few noise standard deviations still give tens of nats within a few steps, so
detection stays fast.

### 1.6 Structure, templates and bindings (C4, C5)

- **Screening (per variable, cheap).**
  - Running cross-moments between the variable's current robust residual and a fixed low-dimensional basis
    ψ(x_i) = [x_i, x_i², tanh(x_i)] of every input i, plus lagged inputs when history columns exist. Cost
    O(J·d_in·3) per step, O(J·d_in) storage.
  - The pool C_j = self + actions + the top-L other inputs by evidence of residual explanation, with L = 6.
  - A pool change triggers an admission transaction: the new candidate's statistics are reconstructed by **exact
    backfill** from the log (RES-G Case 2) for the young versions that need it.
  - With pool size L and in-degree k, a young version holds nP = Σ_{i≤k} C(L, i) parent sets, independent of J.
- **Young → compiled.** When P(MAP parent set) ≥ 0.95 and n ≥ n_c = 200, the version is compiled:
  - it keeps one binding (the MAP set, ordered by role);
  - its statistics are pruned exactly to that block;
  - the other sets go to the archive (recoverable).

  Residual screening keeps running, so a missed parent re-opens the version as a new young child (copy-on-write)
  with exact backfill.
- **Templates across variables.** Two compiled versions (j, v) and (j′, v′) with equal role signatures are merge
  candidates.
  - The merge test is a tempered Bayes factor computed under each *type-consistent role alignment*: self ↔ self,
    action ↔ action, state arguments permuted, which is ≤ 2!·2! alignments for k = 2. It needs the raw evidence
    (re-featurising under the permuted binding), so it runs at sleep from the log or the reservoir. The multiplicity
    is charged to the threshold (+ log #alignments).
  - A successful merge creates a shared template whose statistics are the sums. Each variable keeps its own binding.
  - From then on, evidence from either variable improves both. A *third* variable that has never shown the mechanism
    can identify it zero-shot from its cue or code (E-B4 / E-B9 novel-slot), **provided** that variable's binding
    order has been aligned through at least one other shared template (an **alignment anchor**). Without an anchor
    the role order of a new variable is not identified from its own data, and transfer is not claimed.
- **Synergy.** Parents whose influence is invisible in pairwise residual statistics (parity-like) are not found by
  screening. This is the same failure as X2's greedy promotion (R2-CAUSAL_on_X2 §3.4). VMWM adds a periodic
  "conjunction probe": a tensor-product feature block over random pool pairs, admitted only on cross-fitted gain.
  This reaches order-2 synergy at best. Q-R2CAUSAL-2 stays open.

### 1.7 Nonlinear mechanisms: feature growth per template (C6)

- Each template starts with Φ^(0) = [1, z, RFF(z)], z = role-ordered inputs (F_0 = 1 + d + 32).
- At sleep, a **residual-structure test** runs on the template's evidence: the cross-fitted held-out gain of a
  candidate block Δφ over the robust residuals. Candidate blocks:
  - higher-frequency RFF;
  - tensor products of role pairs;
  - a small MLP trained on the template's reservoir residuals and then frozen as a feature family.
- Admission is a RES-G `AdmissionTransaction`:
  - exact backfill of A_xz, A_zz, B_z from the template's evidence ids (Case 2; zero-fill only when the block is
    provably silent on history, Case 1);
  - cost / capacity accounting;
  - old-capability check on the template's own held-out reservoir.
- The template becomes a **copy-on-write child** with the expanded stack. The parent is archived (sealed parents stay
  selectable until the child is validated).
- Growth is per template, not global. A misspecified template is what made X3 fragment, because misfit is regret,
  and regret triggers spawns. Feature growth is therefore also a false-spawn control (prediction P-CD-5).

### 1.8 Sleep phase: merge, split, calibrate, consolidate (C3)

Every T_sleep = 500 committed transitions, with a bounded budget:

1. **Merge** (within a variable, and across variables for templates): tempered Bayes factor > τ_merge = 0 + log(#tests
   in round). Absorbed statistics go to the archive, so the merge is reversible.
2. **Split / unmerge.**
   - For each non-sealed template with n ≥ 2·n_min, partition its evidence into **provenance runs** (maximal runs of
     consecutive commits).
   - 2-cluster the runs by their per-run posterior means (k-means in the Λ-metric, 5 restarts).
   - Accept if the cross-fitted held-out robust log-likelihood gain of the 2-model split over the single model exceeds
     τ_split = 10 nats.
   - Re-assign exactly by `LinearEvidence.retract` / `observe` on the evidence ids (tolerance-exact in float64;
     bitwise only with canonical-order exact accumulation, RES-G `exact_sum`).
   - Unmerge is the special case where the runs come from an archived merge.

   This is the repair path for R2-ROUTE O3: mechanisms 0 and 1 of variable 3 were averaged for 9,100 steps although
   they differ by 11 noise σ. Their runs are separable by construction. Mode C (reservoir only) can split only the
   reservoir; the rest of the statistics then go to the larger side, an approximation that is recorded.
3. **Self-calibration of τ_new.**
   - Residual bootstrap from the learner's *own* fitted library: resample each template's robust residual reservoir,
     preserving heavy tails and heteroscedasticity by binning on predicted variance.
   - Simulate the null with the current hazards and count false spawns per 10^4 steps.
   - Raise τ_new until the estimated rate is ≤ α_spawn = 0.5 per 10^4 steps per variable.
   - This uses only own data and replaces X3's dev-seed-tuned noise prior (R2-ROUTE O8).
4. **Consolidation** (Part 5 §20): merge, prune archived parents whose children passed validation and whose retention
   policy allows deletion, and compile young versions. Total storage is reported before and after.

### 1.9 Identification: what "causal" means here (C7)

- **For planning,** the agent intervenes only on its actions. The object it needs is P(o_{t+1} | H_t, a_t): the
  next-observation law given the full observable history and action.
  - Under S4 (sequential ignorability), this conditional is the same under every policy that uses only the
    observable history plus independent randomness. A model of it fitted on the agent's own data is valid under the
    planner's interventions wherever positivity holds (G7(a), App. A.3).
  - Markov truncation to o_t breaks this when a hidden state carries information beyond o_t; R2-CAUSAL's hidden-AR(1)
    world is the instance. The error is bounded by how much the truncated posterior of the hidden state depends on
    the policy (G7(b)).
  - VMWM therefore admits lagged observations and the variable's own previous robust residual r_{j,t−1} (an
    innovation feature) as candidate parents. Screening decides whether they enter.
- **Structural state→state edges** (what do(s_i) would do) are a different query. Each edge in a compiled binding
  carries a label:
  - **do-identified**: its parent-set posterior from the interventional-only statistics agrees with the full one (do
    data exist: E-B10 proxy p_do, E-B9 "interventional");
  - **invariance-supported**: the binding's residual law is invariant across ≥ 2 regimes in which *other* variables'
    mechanisms changed. This is invariant causal prediction (Peters, Bühlmann & Meinshausen 2016, arXiv 1501.01332
    [PR, in KB]). The learner's own latent-cause segmentation supplies the environments, so the test is run with the
    learner's segmentation, and segmentation errors weaken it;
  - **predictive-only**: everything else.

  Only the first two are called causal in any report. This answers directive §15 and Q-R2CAUSAL-4.
- **Action dithering.** The planner adds exogenous randomisation of known density (a fraction ζ = 0.1 of actions
  perturbed by N(0, 0.2²), logged as "dithered"). This keeps S4 and positivity true by construction and supplies
  interventional evidence for action edges at a measured cost in return (reported).

### 1.10 Planning with calibrated uncertainty (C8, Component J)

- **Planner and budget.** CEM-MPC (`clr.planning.CEMPlanner`, unchanged) with the benchmark's budget (E-B10: pop 80,
  horizon 8, iterations 3). The budget is counted in **model rows**: one (state, action) → next-state prediction per
  row, identical for all agents.
- **Particles.** Each rollout draws one particle per variable: a version from the filter posterior (per environment
  in a batch, using the env's own filter) and weights from that version's NIG posterior (one Cholesky draw per
  rollout, not per row).
- **Risk-adjusted scoring.** Candidate sequences are scored under P = 4 particles each (pop/4 sequences × 4
  particles: the same rows) by mean − β·std, with β = 0.5.
- **Identification bonus.**
  - If, for a variable on the reward's ancestral set (from the learned bindings), the top-2 versions both have
    posterior ≥ 0.2, the first 2 steps of each rollout get the bonus λ·Σ (μ_v1 − μ_v2)²/σ² — the expected
    information at the inputs the agent chooses (RI Lemma Q2(iv)).
  - The extra rows for the second version are charged by reducing pop (pre-registered).
  - This is "act to identify" (Q-R2CAUSAL-3, R2-ROUTE H5).
- **Positivity guard.** The leverage φᵀΛ⁻¹φ of each row enters the std penalty, so plans that leave the template's
  support are penalised (F6 of X3).
- **Separated metrics** (§22): world-model NMSE (observational and under do() where the benchmark can), planning
  quality given the model (the same planner on the true model versus on ours), end-to-end return, unseen objectives,
  unseen combinations.

### 1.11 Level-5 phenomena: delays, stochasticity, partial observability

- **Delayed effects.** Lagged actions a_{t−1}, a_{t−2} from the history columns are screenable candidates. A delayed
  effect is a parent like any other.
- **Larger transition noise** is absorbed by the learned noise scale and reliability states.
- **Hidden AR(1) confounders.** The innovation feature r_{j,t−1} partially captures them. Correlated innovations
  across variables can be modelled by an optional low-rank residual covariance per joint regime [PLANNED, ablation].
- **Observation noise** (errors in variables) is *not* modelled. It biases templates towards attenuation; this is a
  named limitation (R2-ROUTE §5 Q10).

### 1.12 What is protected, what may change, what is versioned

| object | may change? | how | guarantee |
|---|---|---|---|
| sealed template (statistics, feature stack, binding, seeds) | never in place | copy-on-write child; digest of the full closure (statistics + feature-family parameters + binding + code version + numerical environment) checked by the evaluator (`integrity_manifest`) | G2 (bit, under pinned environment) |
| active (unsealed) template | yes | weighted commits, merges, splits, feature admission (child) | G1 (objective-level, given the assignment) |
| routing state (filter, hazards, usage prior) | yes, every step | forward recursion | none beyond G3 / RI |
| feature families | never in place | admission creates a new family id | RES-G registry immutability |
| population prior, thresholds | at sleep | empirical Bayes, self-calibration | — |
| evidence log | append-only | — | the source of truth for repair |

**Sealing is applied only where cheap and evidently useful.** Templates that are mature (posterior predictive
epistemic std < 0.1 × noise std on the reservoir) and idle for T_idle = 2,000 steps are sealed: one hash, and a child
copy only when they are next revised. Bitwise integrity is *not* attempted for the routing state. RI Cor R1.2 shows
that integrity of modules does not give end-to-end retention, so spending protection effort on routing state would
buy nothing.

### 1.13 Directive §15's six-step failure protocol, mapped to operations

| step | VMWM operation |
|---|---|
| 1 observation reliability | reliability states ρ and the L_rel(u) hypothesis; contamination for isolated outliers |
| 2 uncertainty | epistemic term φᵀΛ⁻¹φ: a predictive that is uncertain in an unexplored region *absorbs* (revision); leverage enters routing and planning |
| 3 can existing mechanisms explain it | the filter over known versions (re-identification) and the L_null mixture |
| 4 new regime | nascent candidates, change-point aware, beating the widened null by τ_new + log R_eff (self-calibrated) |
| 5 feature expansion | sleep residual-structure test plus admission with exact backfill, on a copy-on-write child |
| 6 the old model was wrong | split / unmerge from provenance runs; statistical revision (more data into an unsealed template) is reported under §11 F, never as forgetting |

---------------------------------------------------------------------------------------------------------------------

## 2. Guarantees, with exact assumptions and scope

Scope codes are THEORY-R2's (domain S/R/D/O; arithmetic ex/tol/bit; routing nr/fr/hr/or; function class).
**No guarantee below is a distribution-level retention guarantee without a routing term. By ROUTING_IMPOSSIBILITY
Thm R1 / Cor R1.2, none can be.**

| id | statement | assumptions | scope | status |
|---|---|---|---|---|
| G1 | **Objective exactness per template, given the assignment.** The NIG posterior of a template equals the batch posterior on the weighted multiset of evidence committed to it (weights 1/ρ̂² fixed at commit), independent of order and batching. After admitting a feature block with exact backfill, the expanded statistics equal those of a template trained from the start on [Φ, Δφ] over the same evidence | conjugacy; immutable feature families; evidence log in mode A for backfill (mode C: approximation, error recorded); weights not revised after commit | O; tol in float64 (bit only with canonical order and exactly rounded accumulation, RES-G `exact_sum`); hr (the assignment is learned and path-dependent); weighted NIG-linear on the current stack | [THM-src: X3 T1, verified correct by THEORY-R2]; weighted and backfill extensions [THM-ours, immediate: sums of weighted outer products]; RES-G Case 2 |
| G2 | **Sealed-template invariance.** A sealed template's predictor is identical for every input at every later time, and any change to its dependency closure is detected by the digest | copy-on-write is the only write path to sealed objects; the closure covers statistics, feature-family parameters, binding, seeds, code digest and numerical environment (BLAS, threads); deterministic execution | R (all inputs); bit under a pinned environment; conditional on selection (routing is not covered) | [THM-ours, by construction]; integrity via digests, not probes: probes caught 5-8/20 one-ulp tampers, digests 20/20 [EMP-ours: REPRO-1] |
| G3 | **End-to-end retention bound (corrected T2).** For a clipped loss 0 ≤ ℓ ≤ L_max: E ℓ_t2 ≤ E_{q~law_t2} ℓ(m_{v*}(q)) + L_max·P(some variable on the query's prediction is misrouted). For squared loss with mixture prediction: E‖ŷ − μ*‖² ≤ E[Σ_v p(v \| q)·‖μ_v − μ_{v*}‖²] + E‖μ_{v*} − μ*‖² (Jensen), so wrong posterior mass costs in proportion to the version gap | per-variable versions; the query law at t2 is the evaluation law | D; tol; hr | [THM-ours: THEORY-R2 §7.11 + Jensen]. The routing term is bounded below by RI Thm R1/Q3: **vacuous when versions are indistinguishable**, by necessity |
| G3b | **The filter is the right routing object.** If the HMM routing model (hazards, emissions, version predictives) equals the true joint law of (regime path, history), the filter's MAP decision is the Bayes rule: no learner with the same history misroutes less, so the RI lower bounds are attained. With a plug-in model, the excess misrouting over the Bayes rule is ≤ 2·TV(true, model) on the joint law of (regime, history) | finite regime set at each time; the history is what the learner actually observed | hr; ex | [THM-ours, App. A.1]. Hence the remaining routing error is **model misfit**, which C2 and C6 attack. Windows add nothing a correct filter lacks |
| G4 | **Widened-null false-spawn bound.** Let a candidate start at a stopping time u, and let the null be the mixture N̄ = mean-exp{filter mixture, L_rel(u), L_drift(u)} with contaminated likelihoods tempered by η ≤ 1. Then P(spawn from u \| F_u) ≤ e^{−(τ′−ρ)} + P(sup_{t≤u+W_max} Reg_{u:t}(N̄) ≥ ρ), where Reg is the log-loss regret of N̄ against the true conditional law and Reg(N̄) ≤ min_c Reg(c) + log 3. Expected false spawns ≤ Σ over candidate starts | the truth has a density; ε-contamination and η-tempering keep the decision statistic a non-negative supermartingale under the truth ((q/p*)^η, η ≤ 1, by Jensen) | hr; ex (decision arithmetic tol) | [THM-ours, App. A.2]; extends THEORY-R2 §7.3. The bound is honest about misspecification: Reg grows ~ n·δ_KL, so W_max caps it and τ′ is self-calibrated by residual bootstrap (§1.8) |
| G5 | **Reliability changes do not spawn (Gaussian case).** If on [u, t] the mean function equals the active version's and the noise variance is multiplied by any c > 0, then Reg(L_rel) ≤ ½log(n_u) + ½tr(Λ⁻¹G_{u:t}) + C_prior, so P(spawn from u) ≤ e^{−τ′ + ½log W_max + ½tr(Λ⁻¹G) + C}. For a mature version (n_v ≫ W_max) the trace term is ≈ W_max·F/(2n_v) | Gaussian noise; the active version's mean accurate to its posterior | hr; ex | [THM-ours sketch, App. A.2(iii)]. Non-Gaussian tails: contamination (G9) |
| G6 | **Drift yields at most one version per episode** while commits are suspended; tracking error ≈ forgetting RLS | drift slow relative to the tracker grid; the drift-end test fires | — | **[HYP]**; tested by P-CD-3/4 |
| G7 | **Interventional validity for the agent's own actions.** (a) Under S4 (the action at t depends only on H_t and independent randomness), P(o_{t+1} \| H_t, a_t) is the same under every such policy on the common support; a model of it fitted to the agent's data is valid under the planner's action interventions where positivity holds. (b) A truncated conditional P(o_{t+1} \| o_{t−k:t}, a_t) is policy-dependent when a hidden state is informative beyond the window. The error is ≤ max effect × E·TV(p_π(z \| trunc), p_π′(z \| trunc)). (c) Structural edges are called causal only if do-identified (interventional statistics) or invariance-supported (ICP, Peters et al. 2016 [PR], given correct segmentation) | S4, positivity; (c) the ICP assumptions | D on the support; ex | (a)(b) [THM-ours, App. A.3; standard belief-state argument]; (c) [THM-src] |
| G8 | **Composition.** Per-variable identification of an unseen combination of known versions is as easy as for a seen one, and the planning error is ≤ γR_maxΣ_j ε_j/(1−γ)² with ε_j the TV error of variable j's mixture predictive *under the planner's interventions* (G7) | factored transitions given the parents (A1 of X3) | D on visited support | [THM-src: X3 T3 corollary and T6, both verified correct by THEORY-R2] |
| G9 | **Bounded influence of an outlier.** For every hypothesis pair and every y, the per-observation contribution to any decision statistic is ≤ η·log(1 + (1−ε)C_max/ε), with C_max = sup_y t_h(y)/q_out(y) < ∞ (q_out is Cauchy and wider). The contribution tends to 0 as y moves away from every hypothesis' mean | ν ≥ 1 in each Student-t; q_out shared by all hypotheses | — | [THM-ours, App. A.2(i)]. With scale ratio 10 and ε = 0.01, C_max ≈ 12.5·(1 + (d/10s)²), where d is the distance of the hypothesis' mean from q_out's centre and s the predictive sd. The cap is ≈ 7.1 nats at d = 0, ≈ 7.8 at d = 10s and ≈ 9.4 at d = 30s, growing only as 2·log d beyond. So one observation cannot reach τ′ = 11.1 unless a hypothesis' mean sits > ~70 predictive sd from the filter's mean |

Not guaranteed, and named:
- distribution-level retention of a regime that is indistinguishable from another on the history (RI);
- discovery of synergistic parents beyond pairwise screening;
- interventional correctness of state→state edges from observational data;
- calibration of the version posterior when every template is misspecified in the same direction (tempering helps,
  it does not fix this);
- errors-in-variables;
- the variable factorisation itself;
- generalisation off the visited support of a template. Random-feature readouts degrade there:
  - R2-GEN_on_X1 found 5-7× degradation off the memorised support for X1's analytic learner;
  - R2-GEN_on_X1 also found that compositional power depends entirely on being given the right decomposition, which
    is why S1 is stated as an assumption;
  - VMWM only *flags* off-support queries (leverage) and penalises plans there.

### 2.1 Round-2 counterexamples: which ones VMWM survives (each linked to the prediction that tests it)

| Round-2 finding | VMWM's answer | expected outcome | test |
|---|---|---|---|
| R2-ROUTE O1: online accuracy 0.44 in the first 5 steps after a switch; all six variables jointly correct only 63% | filter with learned hazards and a co-switch hazard boost; mixture prediction | **partially**: RI Cor Q3.1 makes per-switch misroutings ≥ π_min/(2KL) for any learner; VMWM aims at the Bayes rate, not zero | P-B10-R (≥ 0.60 in 0-5 steps) |
| R2-ROUTE O2: straddling and interleaved windows; mixed batches 1.3% | no windows; per-example routing from cue and embedded history; batch-mates never pooled | **survives** by construction (batch invariance checked) | E-B5 history/switch, E-B4 mixed batches, evaluator `B.batch_invariance` |
| R2-ROUTE O3 / R2-CAUSAL §3.4: incorrect permanent reuse (11-σ mechanisms averaged); 18 = 17 + 1 duplicate | hierarchical prior for "new" (a smaller Occam penalty than a flat prior); split by provenance runs; ARI reporting instead of counts | **survives if** runs separate (they do when the averaged mechanisms come from different segments) | P-B4-4, P-B6-4 (ARI) |
| R2-ROUTE O4 / D-R2ROUTE-2: merges not reversible, no re-split | unmerge and split from the evidence log (mode A); archive | **survives in mode A**, partially in mode C | split unit tests; P-B6-4 |
| R2-ROUTE O5: confident (0.99) wrong posterior on zero-information windows | tempering η, contamination, mixture prediction, ambiguity flag, identification bonus | **partially**: posterior error cannot be removed (RI), but its overconfidence can be reduced | P-R-1 (posterior ≤ 0.7 on the wrong version at n = 200; ECE ≤ 0.1) |
| R2-ROUTE O6: T4 breaks under t₃ tails; 317 switches per 10^4 steps in a never-changing misspecified world | contamination (G9), widened null (G4), feature growth reduces misfit, self-calibrated τ | **survives (predicted)** | P-CD-1, P-CD-6, P-B8-1 |
| R2-CAUSAL §3.3: noise-scale jump → duplicate version (3/3) | reliability states + L_rel (G5) | **survives (predicted)** | P-CD-2 |
| R2-CAUSAL §3.3: drift → chain of 2-4 versions, 3-10× the error of forgetting RLS | drift tracker in the null; commits suspended; one version at drift end | **survives (predicted, [HYP])** | P-CD-3/4 |
| R2-ROUTE O7: cost J^2.6-3.4; 15.9 GiB at J = 100 | screened pools, compiled templates | **survives (predicted)** | P-S-1 (per-step cost slope ≤ J^1.3; memory) |
| R2-ROUTE O8: noise prior tuned on a dev seed | learned scale + reliability grid + self-calibrated τ; no family-specific noise prior | **survives (predicted)**; one cross-family hyper-parameter set | all families use the same config |
| R2-CAUSAL §3.2: hidden common cause + state-feedback policy → spurious parents, do-R² −0.14…−0.21 | G7(a) makes action-conditional prediction valid with enough history; innovation feature; edge labels; do-statistics | **partially**: structural edges stay predictive-only without do data or invariance; planning validity holds only to the extent the history captures the hidden state | P-B10-E (edge labels), P-B9-O |
| THEORY-R2 §7.4: adaptive window starts void T3 | no identification windows; spawn candidates charged log R_eff | **survives** | — |
| X2 greedy promotion misses synergy (parity 0.335) | conjunction probe (order 2 only) | **does not survive** beyond order 2 | stated limitation |
| RI Thm R1 / Cor R1.4: indistinguishable regimes | Bayes mixture, explicit ambiguity, act-to-identify when acting | **cannot be survived by any learner**; reported via RI §6.3 | E-B5 indistinguishable (leak control) |

---------------------------------------------------------------------------------------------------------------------

## 3. Persistent memory and active compute (all state counted)

Symbols:
- J variables; d_in inputs per variable (state + action + lagged + cue columns); pool size L; in-degree k;
  nP = Σ_{1≤i≤k} C(L, i) candidate parent sets per young version (actions and self always included, as in X3);
- F features per template (F_0 = 1 + d_role + 32, growing in blocks to F_max);
- M_tpl templates (≈ distinct mechanisms after cross-variable merges); Y young versions alive (≤ Y_max per
  variable); V_j version pointers per variable;
- N experiences; R nascent candidates; Q reliability states (6); K top known versions evaluated per step;
- d_c cue dimension; R_res reservoir per template (mode C); A_arch archived objects.

**Persistent bytes (float64):**

  8 · [ M_tpl·(1 + δ_do)·(F² + F + 2) + M_tpl·(d_c + d_c + 2F)       (templates: NIG stats, do-copy, cue and support stats)
      + Y·nP·(F_0² + F_0 + 2)                                       (young versions)
      + J·d_in·3 + J·(V_j + R)·Q·(1 + 1)                             (screening; filter and hazard state)
      + J·W·(d_in + 1)                                               (pending buffers)
      + A_arch·(F² + F + 2) ]                                        (archive)
  + log:  mode A: N·(d_obs + d_act + d_y + tags)·b_store;   mode C: M_tpl·R_res·(d_role + 1)·8 + digests.

There is no term in the number of tasks. The only term in N is the mode-A log, and it is the price of exact repair
(split / unmerge / backfill / alignment). It is reported separately and excluded at E-B12 budgets it exceeds
(recorded, not reconfigured).

Worked numbers [THM-ours arithmetic from the formula; not measured]:

| setting | VMWM (compiled, mode C) | X3 (R2-ROUTE formula, 3 versions per variable) |
|---|---|---|
| J = 6, L = 6, k = 2, F = 37, 3 versions/var, no sharing | 18 templates × 2 × 1,408 floats ≈ 0.41 MB + young ≤ 6 × 29.6 k floats ≈ 1.4 MB worst case transient | 18 × 29.6 k floats ≈ 4.3 MB |
| J = 100, L = 6, F = 37 → 101 after growth, 3 versions/var | 300 × 2 × 10.4 k floats ≈ 50 MB (F = 101) or 6.8 MB (F = 37) + young ≤ 200 × 29.6 k ≈ 47 MB transient + screening 0.25 MB | 15.9 GiB |
| E-B4 calib (3 slots, K = 6 shared templates, F ≈ 69) | 6 templates ≈ 0.5 MB + cue stats; mode-C reservoirs 6 × 512 × 4 × 8 B ≈ 0.1 MB | — (no cross-slot sharing) |

**Active compute per step:**
- O(J·(K + R + 3)·F²) for the hypothesis predictives (the reliability grid adds only scalars);
- O(J_commit·F²) for rank-1 commits, plus amortised Cholesky refreshes O(F³)/commit-batch;
- O(Y·nP·F_0²) for young versions;
- O(J·d_in) for screening.

This is **linear in J** at fixed L, k and F, against Θ(J·J^k·F²) for X3.

Other costs:
- **Query:** O(Σ_j (K_q·F² + |hist|·K_q·F²)).
- **Planning:** rows × J × F with sampled weights (rows = pop·H·iters, the same for every agent), plus P·J·F²
  per rollout for the particle draws.
- **Sleep:** merges O(M_tpl·K_m·F³); splits O(n_k·F²·iters); admission O(n_k·F·ΔF + (F + ΔF)³); calibration
  bootstrap. The sleep budget is capped at 20% of online compute (pre-registered; overruns are deferred, not
  dropped).

---------------------------------------------------------------------------------------------------------------------

## 4. Routing: what the learner receives and what happens when regimes are indistinguishable

**Inputs** are listed in §1.1. The routing state is the per-variable filter (§1.4). Every routing decision is made by
the same object during learning, acting and evaluation; the evaluator's queries never update it (purity probe).

**Query routing** (§1.4.5):

  p(v | q) ∝ prior_mode(v) · p_cue(κ_q | v) · Π_hist exp ℓ̃_v · [support term].

- *Single-example inference* uses exactly this formula with an empty history.
- *Mixed-context batches* are row-independent by construction.
- *Single vs. mixed outputs* must be bitwise equal in float64 except for BLAS reduction order, which is reported by
  the evaluator's `batch_invariance`.

**Observationally indistinguishable regimes.**
- If p_cue and the history likelihoods coincide for v and v′ (TV = 0), then p(v | q) / p(v′ | q) equals the prior
  odds, and the prediction is the prior mixture. That is the Bayes-optimal predictor of RI Cor R1.1 (E-B5
  "indistinguishable": Σ_r π_r f_r(x)).
- The failure that X3 showed (R2-ROUTE O5: 0.99 posterior on the wrong version from a zero-information window)
  arises when the *fitted* versions differ where the true ones coincide (estimation error on the shared region).
  VMWM's tempering and contamination shrink this.
  - Additionally, at compile time each pair of versions of a variable gets an **agreement region**: the input set
    where their posterior predictives overlap within 1 posterior std, estimated on the union of their reservoirs.
  - Evidence from queries or history inside an agreement region is down-weighted to zero for that pair. The pair is
    then exactly uninformative there, as the truth is.
  - This is a direct, testable fix for O5 (P-R-1).
- When acting, disagreement on the *planned* support triggers the identification bonus (§1.10). When the agent cannot
  or should not explore, the plan is scored under the mixture with a risk penalty.
- Versions that agree on the visited support and differ only off it (RI Cor R1.4) are merged as a Bayes-optimal
  decision for the current behaviour. They become separable again only after the agent visits distinguishing inputs
  *in both regimes*. Merges stay reversible (log), but the separation is **not** recoverable from past data alone,
  and that is reported.

**Reporting** (RI §6.3, adopted in full) for every family with latent regimes:
1. end-to-end score;
2. ORACLE-CTX score (the same library with true version ids; labelled diagnostic);
3. best-module score;
4. routing confusion per variable, single-example and mixed;
5. the evaluator's information lower bound min(π)(1 − TV̂);
6. the leak-detector pair (agreement on the visited support, disagreement on queries). If e_k + e_k′ is
   significantly below 1, the run is flagged as leaking.

Also reported:
- module count;
- **ARI** of (variable, segment) → version against the truth (never a bare count, per R2-CAUSAL §3.4);
- per-version purity;
- spawns, switches, splits and merges per 10^4 steps;
- false spawns in null segments (no true change).

---------------------------------------------------------------------------------------------------------------------

## 5. Pre-registered predictions (written before any check touches a benchmark family)

### 5.0 Protocol for every prediction

- **Evaluation.**
  - Through `clr.evalx` (separate learner process; mixed-context randomised queries; purity probe; kill-restart).
  - Families from `clr.bench`, with presets as named.
  - Final runs on **5 sealed seeds**. Hyper-parameters are fixed on dev seeds {0, 1, 2} and tuning seed 100, as
    **one configuration shared by all families** (no per-family noise prior).
- **Statistics.** Mean and 95% t-interval over seeds. Comparisons against baselines are **paired by seed**.
- **Decision rule.**
  - A prediction is **supported** when the point estimate meets it *and* the paired difference against the named
    baseline has a 95% CI on the predicted side.
  - It is **refuted** when the row's refutation clause holds. These usually concern the upper end of the CI.
  - Otherwise it is **inconclusive**.
- **Named baselines** (all at matched interactions; all model-based agents at identical planning budgets in model
  rows; persistent bytes reported for everyone):
  - **B-MLP**: monolithic MLP + reservoir replay. Supervised families use `clr.neural_replay.Replay` (128-128,
    buffer 1,000), as calibrated by BENCH. RL uses `clr.planning.MLPLearner` with a reservoir + CEM.
  - **B-MLP-H**: B-MLP with the input augmented by the last k = 4 public transitions the learner itself observed.
    This is the history-conditioned comparator R2-ROUTE asked for.
  - **B-RIDGE**: cumulative RF ridge (`clr.analytic.AnalyticLearner`, 512 ReLU RF, γ = 1).
  - **B-X3**: X3 VFML **end-to-end without windows**. X3's code is used read-only; predictions come from the online
    active versions (`current` mode) or from `identify()` on the query's own cue and embedded history only
    (`independent` mode); no evaluator window.
  - **B-OA**: LosseFTL + the same CEM (E-B10).
  - **B-FQI**: model-free `clr.planning.FQIAgent` (E-B10; compute reported).
  - **ORACLE-CTX**: VMWM with true version ids, a labelled diagnostic and never a baseline to beat.
- **Baseline numbers** quoted below are BENCH dev-seed calibration values
  (`results/bench_calibration/CALIBRATION.md`; [EMP-ours: BENCH], dev seeds, n = 3). They locate the thresholds; the
  actual comparison is against baselines rerun on the same sealed seeds.
- Every [HYP] below is a pre-registered prediction about VMWM; none has been run.

### 5.1 E-B4 hidden recurring mechanisms (calib: K = 6 mechanisms, 3 slots, noisy cue σ = 0.2, 40 tasks) — §15 Level 2-3 (block layout public, identity hidden, cue observable)

| id | metric | VMWM prediction [HYP] | calibration (ridge / MLP+replay; ceiling) | refuted if |
|---|---|---|---|---|
| P-B4-1 | final mean sealed R² over `assign_*` | ≥ 0.80, and ≥ best baseline + 0.10 | 0.577 / 0.616; Bayes 0.899 | upper CI < 0.70, or the paired difference CI vs the best baseline lies below +0.10 |
| P-B4-2 | `novel_*` (unseen compositions of trained (slot, mechanism) pairs), zero-shot | ≥ 0.75 | 0.069 / 0.067 | < 0.50 |
| P-B4-3 | `novelslot_*` (a mechanism in a slot where it was never trained), zero-shot | ≥ 0.60; B-X3 ≤ 0.10 (no cross-slot sharing) | −0.259 / −0.214 | < 0.30 |
| P-B4-4 | templates; ARI of (slot, task) → template vs the truth | 6 ≤ templates ≤ 9; ARI ≥ 0.80; slope ≤ 0.02 templates/task once all K were seen | — | templates > 12 or ARI < 0.60 |
| P-B4-5 | §11 C forgetting on `assign_*` (mean / worst) | ≤ 0.01 / ≤ 0.05 | 0.078 / 0.305; 0.085 / 0.395 | mean > 0.03 |
| P-B4-6 | per-slot query routing accuracy (single cue) | ≥ 0.93 (Bayes single-cue ≈ 0.95) | — | < 0.88 |
| P-B4-7 | `no_cue` control | not significantly above Bayes (−0.002) | −0.172 / −0.208 | significantly above Bayes ⇒ leak flag |
| P-B4-8 | `hard_cue` (σ = 0.35, Bayes routing ≈ 0.76) | ≥ Bayes ceiling − 0.10 | — | < Bayes ceiling − 0.20 |

### 5.2 E-B5 contextual conflict, by level

| id | level (§15 analogue) | VMWM [HYP] | calibration (ridge / MLP; Bayes) | refuted if |
|---|---|---|---|---|
| P-B5-1 | observable (L2-3) | ≥ 0.98; **no advantage claimed** | 0.983 / 0.984; 0.997 | < 0.95 |
| P-B5-2 | noisy (L3) | ≥ 0.93 | 0.872 / 0.861; 0.957 | < 0.89 |
| P-B5-3 | missing (L4) | ≥ 0.53 | 0.500 / 0.480; 0.573 | < 0.48 |
| P-B5-4 | history (L4: regime only from action-outcome evidence) | ≥ 0.85; `switch` split ≥ max(baselines) + 0.30 and not above Bayes_switch | 0.317 / 0.457; 0.996; switch −0.279 / −0.517 | < 0.65, or switch < max(baselines) + 0.10 |
| P-B5-5 | indistinguishable (control, Thm R1) | within 0.05 of Bayes (0.229), not significantly above it | 0.216 / 0.205; 0.229 | significantly above Bayes (leak) or < Bayes − 0.10 |
| P-B5-6 | version-posterior ECE vs the evaluator's regime | ≤ 0.05 (noisy), ≤ 0.10 (history) | — | > 0.15 |

### 5.3 E-B6 revision and recurrence (A→B→C→A→B, silent switches, prequential) — §15 Level 4-5 without delay

| id | metric | VMWM [HYP] | calibration (ridge / MLP) | refuted if |
|---|---|---|---|---|
| P-B6-1 | current-regime final R² (calib) | ≥ 0.90 | 0.234 / 0.730 | < 0.80 |
| P-B6-2 | savings = 1 − preq_mse_recurrence / preq_mse_first_appearance | ≥ 0.80; within 0.05 of B-X3 or above it (X3 is strong at exact recurrence: no superiority claimed) | 0.308 / 0.033 | < 0.60 |
| P-B6-3 | `final_on_same_regime_old_phases` | ≥ 0.90 | 0.212 / 0.723 | < 0.80 |
| P-B6-4 | versions per channel (truth 3); ARI | exactly 3 in ≥ 4/5 seeds, ≤ 4 in all; ARI ≥ 0.90; versions ≤ B-X3's versions | — | > 5 in any seed or ARI < 0.75 |
| P-B6-5 | re-identification latency after a recurrence | median ≤ 1 event (16 samples) | — | median > 3 events |
| P-B6-6 | `sparse` preset: unchanged channels | 1 version in ≥ 4/5 seeds; retention ≥ 0.95 | ridge 0.734, MLP 0.898 overall | unchanged channel spawns in ≥ 3/5 seeds |
| P-B6-7 | `long` preset (12 phases): plasticity | savings at the last recurrence ≥ savings at the first − 0.05; versions ≤ 4 per channel | — | savings drop > 0.15 |

### 5.4 E-B9 novel causal compositions, sealed evaluation worlds (calib: noisy codes) — §15 Level 3 (codes) / Level 4 (`no_context`)

| id | metric | VMWM [HYP] | calibration (ridge / MLP) | refuted if |
|---|---|---|---|---|
| P-B9-1 | `novel_zero_shot` (sealed pool) | ≥ 0.70 | 0.263 / 0.315 | < 0.50 |
| P-B9-2 | `novel_dev_zero_shot` | ≥ 0.70 | 0.331 / 0.357 | < 0.50 |
| P-B9-3 | `novelslot_zero_shot`; separately on the untrained-pair variable | ≥ 0.45 overall; ≥ 0.30 on that variable **when an alignment anchor exists** (diagnostic reported, §1.6) | 0.189 / 0.245 | overall < best baseline + 0.10 |
| P-B9-4 | few-shot (k_shot = 2): cumulative vs fresh VMWM | cumulative ≥ 0.85 and ≥ fresh + 0.10 (positive transfer) | ridge 0.419 vs fresh 0.841 (negative transfer); MLP 0.634 vs 0.177 | cumulative < fresh |
| P-B9-5 | `unseen_region` (held-out state shell) | ≥ 0.65; **not** claimed better than the baselines (RFF extrapolation) | 0.754 / 0.787 | < 0.55 |
| P-B9-6 | `codes` preset (exact codes) novel zero-shot / `no_context` preset | ≥ 0.85 / zero-shot ≤ 0.45 (no information), few-shot ≥ 0.70 | — | codes < 0.75 |
| P-B9-O | `observational` preset (behaviour policy on observed state, no hidden variable: S4 holds) | novel zero-shot ≥ 0.9 × VMWM on `iid` (G7(a)) | — | < 0.8 × iid |
| P-B9-7 | templates vs library size M = 8 | ≤ 12 templates; ARI ≥ 0.8 | — | > 16 |

### 5.5 E-B10 continual RL — **levels 1-5 reported separately**

Offline transition proxy (sealed R² of the one-step delta; oracle = full hidden state):

| id | level | VMWM [HYP] | ridge / MLP; oracle | refuted if |
|---|---|---|---|---|
| P-B10-1 | L1 (parents and ids given: PRIVILEGED diagnostic) | ≥ 0.95 | 0.859 / 0.893; 0.996 | < 0.92 |
| P-B10-2 | L2 (parents given, no context, history 1) | ≥ 0.75 | 0.382 / 0.313; 0.996 | < 0.55 |
| P-B10-3 | L3 (unknown parents, codes) | ≥ 0.92 | 0.858 / 0.868; 0.996 | < 0.88 |
| P-B10-4 | L4 (hidden confounders, obs noise, noisy codes, history 1) | ≥ 0.75 | 0.582 / 0.598; 0.954 | < 0.65 |
| P-B10-5 | L5 (delay 1, noise 0.08, confounders, no context, history 2, sparse shifts) | ≥ 0.68 | 0.559 / 0.504; 0.902 | < 0.60 |
| P-B10-E | parent recovery and edge labels | edge AUROC ≥ 0.90 (L3), ≥ 0.80 (L4, L5); ≤ 10% of spurious edges labelled causal; with the p_do = 0.2 do-data, confounded children's true edges do-identified | — | > 25% of spurious edges labelled causal |
| P-B10-V | versions per variable vs distinct mechanisms visited | ≤ 1.5× at L2-L5 | — | > 2× |

Interactive continual control (normalised return; every model-based agent uses CEM pop 80, H 8, iters 3 = 1,920
model rows per decision and environment; matched interactions):

| id | level | VMWM final / unseen objectives [HYP] | smoke calibration ridgewm (1 seed) | refuted if |
|---|---|---|---|---|
| P-B10-6 | L1 | ≥ 0.80 / ≥ 0.80 | 0.704 / 0.786 | final < 0.70 |
| P-B10-7 | L2 | ≥ 0.65 / ≥ 0.65 | — | < 0.50 |
| P-B10-8 | L3 | ≥ 0.78 / ≥ 0.80 | 0.664 / 0.768 | < 0.68 |
| P-B10-9 | L4 | ≥ 0.55 / ≥ 0.55 | — | < 0.40 |
| P-B10-10 | L5 | ≥ 0.30 / ≥ 0.40 | 0.050 / 0.302 | < 0.15 |
| P-B10-11 | vs baselines | ≥ best of {ridgewm, B-MLP, B-OA, B-X3} + 0.08 at each of L3, L4, L5 (paired over tasks × seeds); vs B-FQI on unseen objectives ≥ +0.30 (FQI zero-shot ≤ 0.35); forgetting mean ≤ 0.03 at every level | — | VMWM ≤ the best baseline at 2 of L3-L5 |
| P-B10-R | online all-variable routing accuracy 0-5 steps after a variant change (from `diagnostics()`, scored by the evaluator) | ≥ 0.60 (X3 on MechWorld: 0.44 [EMP-ours: R2-ROUTE]) | — | < 0.45 |
| P-B10-P | separated metrics (§22): planning-given-model gap = return(true model, same planner) − return(VMWM model) | ≤ 0.15 at L3; ablating the particles (MAP, P = 1) loses ≥ 0.03 at L4-L5 | — | ablation gains ≥ 0.03 at both L4 and L5 |

### 5.6 Other families (where relevant)

| id | family | VMWM [HYP] | calibration | refuted if |
|---|---|---|---|---|
| P-B8-1 | E-B8 h100/h1000/h10000: the single output is a stationary f(x, e), so **every spawn is false** (a long-horizon false-spawn null under misspecification) | ≤ 2 versions at every horizon; false spawns ≤ 1 per 10^4 steps | — | > 5 versions at h10000 |
| P-B8-2 | E-B8 acquisition | acq_late ≥ ridge (h1000 0.751, h10000 0.551) and ≥ MLP − 0.10 (0.874, 0.910); acq_new_mech ≥ 0.55 | as left | acq_late < ridge |
| P-B1-1 | E-B1 compatible stream | 1 version in ≥ 4/5 seeds (≤ 2 in all); final within 0.03 of B-RIDGE on the same features; late low-energy directions **not** improved (no claim) | ridge 0.735 | ≥ 3 versions in any seed |
| P-B2-1 | E-B2 random associations | ≤ 3 versions (memorisation must not fragment); recall ≤ B-RIDGE at equal bytes + 0.02 (no advantage claimed) | ridge 0.605 | > 10 versions |
| P-B3-1 | E-B3 | within ±0.05 of B-RIDGE on every split (not targeted) | ridge 0.934 → 0.457 | — |
| P-B7-1 | E-B7 feature expansion (calib, zero) | phase-1 final ≥ 0.85 (copy-on-write + support routing); phase-2 final ≥ 0.75 (feature growth) | ridge −0.442 / 0.805; MLP −0.852 / 0.715 | phase-1 final < 0.60 |
| P-B7-2 | E-B7 `overlap` (Case 2) | exact backfill beats a zero-fill ablation on phase-1 retention by ≥ 0.05 | — | zero-fill ≥ exact |
| P-B11-1 | E-B11 kill-restart | 100% of rows bitwise equal, filter state included (pinned environment) | ridge/MLP bitwise | any non-bitwise row without an environment change |
| P-B12-1 | E-B12 (base E-B4, strict bytes, mode C) | ≥ 0.75 at 1 MiB and 4 MiB; ≥ MLP at 256 KiB; **below** MLP at ≤ 64 KiB | MLP 0.633 / 0.660 / 0.532 / 0.444 / 0.154 | < MLP at 1 MiB |
| P-S-1 | scaling (synthetic clr.worlds families, J = 6, 12, 24, 48; well-specified, no change) | per-step cost slope ≤ J^1.3; per-version persistent bytes independent of J; 0 false spawns in ≥ 90% of variables over 3,000 steps | X3 J^2.6 | slope > J^2 |
| P-R-1 | R2-ROUTE's indistinguishable construction (versions coinciding on s0 ≤ 0.1; window confined to s0 ∈ [−1, 0]) | mean posterior on the wrong version ≤ 0.70 at n = 200 (X3: 0.99); ECE ≤ 0.10 | — | ≥ 0.90 |

### 5.7 Directive §29 levels targeted

| level | targeted? | how / where | expected verdict |
|---|---|---|---|
| 1 protected computation | **partially, cheaply**: sealed templates only | closure digests + copy-on-write, evaluator-recomputed (`integrity_manifest`) | pass for sealed templates; routing state explicitly out of scope (RI Cor R1.2) |
| 2 numerical cumulative learning | **yes** | G1: weighted NIG = batch weighted NIG; exact backfill = training from the start on the expanded stack (tolerance, float64) | pass within declared tolerance |
| 3 behavioural continual learning | **conditional** | E-B4 / E-B6 / E-B9 on routing-identifiable streams: mean old-capability degradation ≤ 0.005 and worst ≤ 0.02 *measured where the evaluator's information bound permits* | likely pass on E-B6 recurring regimes and E-B4 `assign_*`; fails by necessity on indistinguishable regimes |
| 4 cumulative intelligence | **primary** | E-B4 novel / novel-slot, E-B9 novel + few-shot, E-B10 unseen objectives, against strong matched baselines | the main claim |
| 5 efficient lifelong learning | **primary** | templates track mechanisms (ARI, slope per task); all state counted incl. log; E-B8 null growth | main claim; mode-A log is O(N) and reported |
| 6 CAM decision usefulness | later (§7) | Stage C on camrehab | — |
| 7 long-horizon integrity | yes | E-B11 restart bitwise + continued learning; E-B8 h10000 | pass expected |

### 5.8 Synthetic change-detection suite (CD-SUITE) — the feasibility check

This suite uses the well-specified generator of `reviews/R2/checks/R2-CAUSAL_on_X3_change_detection.py` (X3's
feature bank, J = 4, σ = 0.05, matched prior; only variable 0 manipulated) and the **identical random streams**.
X3-FML numbers from that check are the comparator [EMP-ours: R2-CAUSAL]. It is not a benchmark family. Predictions
for VMWM's change core (C2 only: filter + reliability + drift + contamination + candidate spawn test; no templates,
no feature growth, no sleep):

| id | scenario | VMWM core [HYP] | X3 FML (R2-CAUSAL, 3 seeds) |
|---|---|---|---|
| P-CD-1 | heavy tail (t₃, same variance) | 1 version in 3/3 seeds | 1, 1, 1 |
| P-CD-2 | noise σ × 3 for 1,000 steps, mechanism unchanged | no spawn in ≥ 2/3 seeds | 2, 2, 2 (spawn in 3/3) |
| P-CD-3 | drift A → B over 500 steps | ≤ 2 versions; NMSE during drift ≤ 1.5 × ForgetRidge | 5, 4, 4; 0.09-0.14 vs 0.02-0.05 |
| P-CD-4 | drift over 2,000 steps | ≤ 2 versions; NMSE ≤ 1.5 × ForgetRidge | 5, 3, 5; 0.03-0.06 vs 0.003-0.007 |
| P-CD-5 | abrupt A → B → A | 2 versions; detection delay to B ≤ 5 steps; back to A ≤ 2 steps | 2, 2, 2; 2 and 1 steps |
| P-CD-6 | misspecified never-changing world (tanh mean of the true parents) | ≤ 1 spawn and ≤ 20 switches per 3,000 steps | measured in the same check |

### 5.9 Feasibility check results: CD-SUITE [EMP-ours] (run after §5 was written)

**Script and data.** `checks/cd_suite.py`; per-run JSON in `checks/runs/`; summary in `checks/cd_suite.json`;
console in `checks/cd_suite.out`. CPU 53, 1 thread, ≈ 7 CPU-min for 60 runs.

**What was compared.**
- *World:* R2-CAUSAL's X3 change-detection generator, copied line by line. **Stream identity verified**: rerunning X3
  FML on abrupt_recur seed 0 reproduces R2-CAUSAL's events, versions and window NMSE bitwise
  (`stream_identity_check`).
- *VMWM:* only the C2 change core on one variable — filter × reliability grid, contamination, candidates with
  L_new / L_rel / L_drift / L_null, drift episodes, fixed-lag weighted commits. **No sleep phase, so no merge or
  split**; no templates, no feature growth, no hierarchical prior; η = 1. Same feature bank and matched prior as FML.
- *Comparators:*
  - X3 FML seeds 0-2 from R2-CAUSAL's JSON (identical streams), seeds 3-4 rerun here (X3 code read-only);
  - ForgetRidge (RLS, forgetting 0.98) the same way;
  - FML on the two new scenarios (null, misspec) rerun here.

**Seeds.** Seed 0 was the prototype's **development seed**. Four implementation defects were found and fixed on it
before the frozen run:
1. Kalman covariance wind-up → a bounded information-form forgetting ridge;
2. per-candidate trackers starting from a mature posterior → persistent shadow trackers on every parent set;
3. the drift-end test compared unlike models → a like-for-like settle model, with the tracker carrying its own
   variance state;
4. the drift-entry threshold of 5 nats was not corrected for the multiplicity of candidate starts → τ_new + log 3
   (the G4 logic).

**Seeds 1-4 are held out.**

| scenario (truth for var0) | VMWM versions, seeds 0 \| 1 2 3 4 | X3 FML versions, seeds 0 1 2 \| 3 4 | VMWM window NMSE (× ForgetRidge for drift) | FML window NMSE (× ForgetRidge) | verdict |
|---|---|---|---|---|---|
| null (1 version) | 1 \| 1 1 1 1; 0 switches | 1 1 1 \| 1 1 | 0.0046 \| 0.0046 0.0034 0.0056 0.0052 | 0.010 0.006 0.008 \| 0.007 0.013 | control: both clean |
| heavy tail t₃ (1) | 1 \| 1 1 1 1; 0 switches | 1 1 1 \| 1 **2** (seed 4: spawn at 741, 3 switches) | 0.0053 \| 0.0051 0.0045 0.0054 0.0049 | 0.008 0.011 0.010 \| 0.011 0.015 | **P-CD-1 supported** (5/5) |
| noise σ×3 for 1,000 steps (1) | 1 \| 1 1 1 1; 0 switches | **2 2 2 \| 2 2** | 1e-4 in all 5 | 0.055 0.027 0.011 \| 0.036 0.050 | **P-CD-2 supported** (5/5 no spawn; FML spawned in 5/5) |
| drift A→B over 500 steps | 2 \| 2 2 2 2 (one drift episode + one end-of-drift version in every seed) | 5 4 4 \| 4 6 | 1.22× \| 1.33 1.17 1.24 1.46× | 2.7 4.4 3.3 \| 3.2 1.4× | **P-CD-3 supported** (≤ 2 versions, ≤ 1.5× in 5/5) |
| drift over 2,000 steps | 2 \| 1 2 1 2 | 5 3 5 \| 4 6 | 1.20× \| 1.15 1.30 1.25 1.20× | 8.8 9.0 6.9 \| 12.8 5.7× | **P-CD-4 supported** (5/5) |
| abrupt A→B→A (2) | 2 \| 2 **3** 2 **3** | 2 2 2 \| 2 2 | after the switch to B: 0.40 \| 0.26 0.39 0.22 0.29; after the return: 0.047 \| 0.035 0.010 0.002 0.036 | 0.32 0.41 0.66 \| 0.25 0.31; 0.048 0.037 0.037 \| 0.050 0.035 | **P-CD-5 refuted**: detection delay 7 \| 8 7 6 7 steps (predicted ≤ 5; FML 2); re-identification of A 0 steps in 5/5 (FML 1-4); a duplicate B fragment in 2/4 held-out seeds |
| misspecified, never changing (1) | **2** \| 1 1 1 1; switches **30** \| 0 0 0 0 | 1 1 1 \| 1 1; 0 switches | 0.041 \| 0.079 0.075 0.210 0.056 | 0.042 0.086 0.075 \| 0.203 0.058 | **P-CD-6 partially refuted** (dev seed 0: a false drift episode at t = 99, then a duplicate version and 30 switches; held-out 4/4 clean). In this mildly misspecified world X3 showed no churn either, so the comparison does not discriminate |

**What the check supports, within its scope.** On a synthetic single variable with the true parent set in the
search space, widening the null does what C2 claims:
- noise-scale jumps and drift stop creating mechanism versions (1 and 2 versions, against 2 and 3-6 for X3);
- tracking error during drift stays within 1.15-1.46× of forgetting RLS, against 1.4-12.8× for X3;
- heavy tails stay clean;
- the stationary null stays clean, with lower one-step NMSE than X3.

**What it refutes or does not test.**

1. **Bounded influence costs detection speed.** Abrupt changes are detected in 6-8 steps instead of 2, and the
   first 100 steps after the switch have similar NMSE (0.22-0.40 against 0.25-0.66). This is the price of capping
   each observation's evidence (G9) and of the 11.1-nat threshold. Q-SYNMECH-2 asks for a schedule that keeps the
   robustness without the delay.
2. **Young versions are at a structural disadvantage.** All the remaining false events — 2 duplicate B fragments,
   and the dev-seed early drift episode — have the same cause. Fresh hypotheses (candidates, trackers) use every
   observation at once, while a young version learns only through 20-step-lagged commits. This is an
   implementation-level asymmetry of the design, mirroring X3's asymmetry lesson (C-X3-12).
3. Not tested here:
   - merges and splits (the sleep phase), which are the designed remedy for duplicates;
   - feature growth, templates, routing of queries, planning;
   - anything with more than one manipulated variable;
   - every benchmark family.

### 5.10 Design amendments forced by the check (the §5 predictions are unchanged)

- **A1 (amends §1.4 step 3).** The drift-entry and reliability-entry thresholds are τ_new + log R_eff, not 5 nats.
  They are e-tests over the same multiplicity of candidate starts (G4). The drift-*end* test stays at 5 nats: it is
  a single test per settle window.
- **A2 (amends §1.4 step 4).** Young versions, with n < n_young = 200, receive **provisional, retractable commits
  without lag**: `LinearEvidence.observe` with evidence ids, and `retract` if fixed-lag smoothing later reassigns the
  transition. Candidates and trackers are then compared against a version that has seen the same data. Mature
  versions keep the lag.
- **A3.** The sleep-phase merge (§1.8.1) is **required**, not optional: duplicates arise even in a well-specified
  world without it. P-CD-5's version count is expected to hold only with A2 or merges. The refutation of P-CD-5
  stands as recorded.
- **A4.** CD-SUITE becomes experiment 1 of §6 with A1-A2 and the sleep phase implemented, run on fresh seeds (5-9)
  before any benchmark family. Its stop rule is extended: if the detection delay at A2 is > 5 steps on abrupt changes
  of ≥ 1 noise σ per feature-norm, the contamination scale is the first ablation.

---------------------------------------------------------------------------------------------------------------------

## 6. Minimal implementation plan (for a Phase-5 implementation team that did not design VMWM)

**Location.** A new package `src/clr/vmwm/`.

**Reuse, do not fork** [PLANNED]:
- `clr.components`: `LinearEvidence` (evidence ids, retraction, merge, `expanded` backfill, `pruned`), `FeatureRegistry`,
  `AdmissionTransaction`, `exact_sum`;
- `clr.routing.modules` (`NIGModule`, `fresh_loglik`, RFF);
- RES-E's `clr.mech` modules (nig / detect / structure / identify), once they land, if their interfaces fit. VMWM's
  robust layer then sits on top of them;
- `clr.planning` (`CEMPlanner`, `run_control_stream`, `FQIAgent`, `LosseFTL`, `MLPLearner`);
- `clr.bench` and `clr.evalx` unchanged.

**Modules, in build order.** Each module comes with tests in `tests/test_vmwm.py`.

| # | module | content | tests (must pass before the next step) |
|---|---|---|---|
| 1 | `robust.py` | contaminated and tempered Student-t log-likelihoods; reliability grid; IG variance re-estimation (L_rel); Kalman random-walk tracker (L_drift) | reduces exactly to NIG when ε = 0, η = 1, ρ = 1; G9 cap holds numerically; tracker equals RLS-with-forgetting on a linear stream |
| 2 | `template.py` | Template (role signature, feature stack, weighted NIG via `LinearEvidence`, do-statistics, cue and support statistics, provenance, seal / digest / copy-on-write, `state_dict`) | weighted posterior = batch (tolerance 1e-10 rel.); retract-then-observe identity; sealed digest changes on any closure byte; bitwise save → load |
| 3 | `variable.py` | screening statistics, pool, young versions with BMA over pool subsets, compile, binding, pending buffer, fixed-lag commit | pool selects the true parents on a linear toy; compile equals the pruned exact model; backfill on pool change equals from-scratch statistics |
| 4 | `filter.py` | factored sticky HMM forward filter over (version × ρ × drift); nascent candidates; spawn e-value with log R_eff; reliability / drift episodes; co-switch hazard boost; query posterior (modes `current` / `independent`, cue, embedded history, agreement regions) | filter equals brute-force HMM marginals on a 3-state toy; null false-spawn rate ≤ e^{−τ}·(#starts) in a Bayesian-well-specified simulation (THEORY-R2's control); predict() leaves the state digest unchanged |
| 5 | `sleep.py` | merge (within and across variables, role alignment), split / unmerge by provenance runs, feature admission (RES-G), residual-bootstrap τ calibration, consolidation, budget cap | split recovers two averaged mechanisms on a planted toy; unmerge restores archived statistics exactly; admission equals joint training on the expanded stack |
| 6 | `learner.py` | `clr.core` Learner API for evalx (`observe`, `predict`, `predict_uncertainty`, `state_dict` / `load_state_dict`, `resources` with every array counted, `diagnostics` with routing per variable / spawns / ARI inputs, `integrity_manifest` for sealed templates); layout adapters from `public_info` for E-B1…E-B9 | evalx negative controls pass (purity, canaries, restart bitwise); `end_task` no-op digest control |
| 7 | `planner.py` | budget-matched particle CEM (custom step function on `CEMPlanner`); per-environment filters for batched evaluation episodes; dithering; identification bonus; positivity guard; agent class for `run_control_stream` (ignores `end_task`, uses `begin_episode` as an episode start) | rows per decision equal to the baseline's (counted by a wrapper); P = 1 MAP reduces to a deterministic MPC |
| 8 | `baselines.py` | B-X3 adapter (X3 code read-only, no windows), B-MLP-H, ORACLE-CTX diagnostic | B-X3 reproduces X3's online event log on X3's stream (bitwise) |

**Experiment order** (each registered in `experiments/REGISTRY.jsonl` before it runs; dev seeds first, then sealed):
1. CD-SUITE extended to all of C2 + P-R-1 + P-S-1 (synthetic; cheap; decides whether the core works);
2. E-B6 (calib, sparse, long);
3. E-B5 (all levels);
4. E-B4 (calib, no_cue, hard_cue);
5. E-B9 (calib, codes, no_context, observational);
6. E-B10 offline proxy L1-L5;
7. E-B10 interactive L1-L5;
8. E-B8 h100/h1000 (h10000 only if the per-step cost allows);
9. E-B7, E-B1, E-B2, E-B3 (secondary);
10. E-B11, E-B12.

**Pre-registered ablations:** −reliability, −drift, −contamination (ε = 0, η = 1), −hierarchical prior for new,
−split, −feature growth, −screening (full enumeration at small J), MAP vs mixture prediction, P = 1 vs 4 particles,
−identification bonus, −co-switch hazard, mode A vs mode C, VMWM vs the β-divergence BOCPD arm (Knoblauch et al.)
in place of contamination.

**Pre-registered negative controls** (in addition to evalx's):
- `end_task` delivered vs withheld: state digests must be equal;
- the RI leak-detector pair;
- ORACLE-CTX reported only as a labelled diagnostic;
- a frozen library after 25% of the stream (how much online learning matters);
- shuffled order within inferred segments (G1 order invariance within tolerance).

**Compute budget** (1 thread per process; estimates [HYP], scaled from the calibration wall times):
- CD-SUITE ≈ 0.5 CPU-h;
- supervised families E-B1…E-B9, 5 sealed + 3 dev seeds, VMWM + 4 baselines ≈ 8 CPU-h;
- E-B10 interactive, 5 levels × 5 seeds × 7 agents: ridgewm took 56-98 s per level and seed, and VMWM is expected
  at ~5-10× ⇒ ≈ 10 CPU-h;
- ablations ≈ 6 CPU-h;
- total ≈ 25 CPU-h, i.e. about one day on 2 CPUs of the CLR lane.

The stop rule is pre-registered: if CD-SUITE refutes P-CD-2 or P-CD-3, fix C2 before any benchmark run (no
benchmark-family tuning to rescue the core).

---------------------------------------------------------------------------------------------------------------------

## 7. CAM integration path (Part 5 §30 Stage C; Part 6 item 10)

Constraints that bind (directive §6, §30, Part 6): research copies only; no change to live CAM's learned-policy
authority, promotion, verification or safety gates; no deployment.

1. **Stage C0 — measure before building (prerequisite, answers Q-X3-4).**
   - On REHAB-A's faithful research copy (`cam_rehab/common/camrehab`) and on CAM's own effect data (read-only
     copies), measure whether CAM's typed state fields show sparse in-degree and recurring mechanism versions.
   - If they do not (e.g. CAM's effect data are not factorable into typed fields with in-degree ≤ 3), VMWM degenerates
     to a single-version analytic head per field. That is Stage B (REHAB-B's persistent analytic head), and Stage C
     is not pursued.
   - This decision rule is pre-registered.
2. **Stage C1 — VMWM behind a CAM-compatible prediction interface.**
   - REHAB-A's environment is `clr.worlds`-based goal reaching: 4 observed variables, 2 action dimensions, 6 proposed
     actions per decision, observation noise 0.05, verified outcomes with a lag of 2 [CODE
     cam_rehab/common/camrehab/envs.py, REHAB-A INTERFACE v1.1].
   - VMWM learns from `result(payload)` next observations: each update is an *observed transition*, independent of
     bootstrapped value targets. This removes AUDIT-1's dominant failure: 81% of core step length came from
     near-zero-information LCL steps.
   - VMWM's features are its own immutable families on raw typed fields, not CAM's continually changing shared trunk.
     AUDIT-1: every learned head depended on that trunk.
3. **Stage C2 — decision scorer.**
   - A new agent condition `mech` (in our own files, following REHAB-A's agent API: `decide`, `result`, `verified`,
     `begin_episode`, `save` / `load`) scores each of the 6 proposals by H-step particle rollouts toward the episode
     goal (risk-adjusted, §1.10).
   - It is compared at matched decision budgets with REHAB-A's conditions: `frozen`, `context`, `retrieval`,
     `parametric`, `combined`, `cam_live`, `param_init`.
   - Plus `mech_reset`: the library replaced by its initial state, i.e. the parametric-knowledge-removed control of
     §30 Stage F.
4. **Stage C3 — persistence and lineage retention (Stage E).**
   - The library persists across warm starts (`save` / `load`, bitwise).
   - Per-template held-out prequential scores and sealed digests go into a lineage log, so the promotion check
     compares each template against its historical best across runs. AUDIT-1: the gate missed degradation across
     warm starts.
5. **Part 6 item 10 — the simplified CAM research variant.**
   - VMWM + proposal scorer, with no 86 M-parameter experiential trunk, compared directly against `cam_live` on the
     same sealed evaluator.
   - Pre-registered [HYP] on the `informative` regime, after 40 learning episodes per family, 5 sealed seeds:
     - `mech` held-out normalised return ≥ `cam_live` + 0.25 and ≥ `parametric` + 0.15;
     - `mech_reset` loses ≥ 0.20 against `mech` (the learned parameters cause the improvement: §29 Level 6 evidence);
     - a fresh-process restart is bitwise equal;
     - on families revisited after 4 other families, the return is within 0.03 of the first visit's best (Level 3 on
       recurring families).
   - On the live-like `sparse` regime (unreachable targets) **no advantage is predicted**: every condition stays ≈ 0,
     because nothing in a world model can create reward where none is reachable.
6. **Towards live CAM (not in this initiative).**
   - The candidate slot is CAM's effect / consequence model. REHAB-B read `predict/world.py` and
     `predict/consequence.py` at the pinned fork [per cam_rehab/B/PROGRESS.md; **not verified by SYN-MECH**].
   - Any use would enter as a *prediction provider* whose authority is earned through CAM's existing gates, never by
     raising alpha.
   - The factorisation layer (typed fields → variables) is the main risk (S1, X3 F13) and must itself be versioned.

---------------------------------------------------------------------------------------------------------------------

## 8. What would kill this design (decision points, pre-registered)

1. **CD-SUITE refutes P-CD-2 / P-CD-3** (the widened null does not stop reliability or drift spawns): C2 is wrong.
   Revisit before any benchmark run.
2. **B-MLP-H reaches VMWM within 1.5× median NMSE on E-B6 and E-B10 L4-L5** (R2-ROUTE's refutation criterion,
   adopted). Then explicit versioning is not what produces the gains; a history-conditioned network does it.
3. **Novel-slot transfer fails (P-B4-3 and P-B9-3)** while novel composition succeeds. Templates shared across
   variables are not discovered; VMWM collapses to X3 plus fixes.
4. **P-B8-1 fails** (spawns grow over 10^4 shifts in a stationary world). Self-calibration does not control
   misspecification, and growth will not track mechanisms at scale (Level 5 fails).
5. **P-B10-11 fails at ≥ 2 of L3-L5**. The mechanism-first world model does not beat simpler world models where it
   matters (confounding, delays, sparse shifts).
6. **E-B12 shows MLP + replay dominating VMWM at every budget ≥ 256 KiB.** Then SYN-SIMPLE wins the memory frontier.

---------------------------------------------------------------------------------------------------------------------

## Appendix A — short proofs [THM-ours]

**A.1 (G3b, plug-in Bayes routing).** Let (κ, H) have joint law P under the truth and P̂ under the model. Let δ̂ be
the Bayes (MAP) rule for P̂, and δ* the one for P. For any rule δ, the 0-1 risks satisfy
|R_P(δ) − R_P̂(δ)| ≤ TV(P, P̂), because the risk is the expectation of an indicator. Hence
R_P(δ̂) ≤ R_P̂(δ̂) + TV ≤ R_P̂(δ*) + TV ≤ R_P(δ*) + 2TV. If P̂ = P, then δ̂ = δ* is Bayes, and by definition no
learner using H does better; RI Thm R1 / Q3 bound R_P(δ*) from below. ∎

**A.2 (G4, G5, G9).**
(i) *G9.* Write g_h = (1 − ε)t_h + εq. For any pair,
g_h/g_h′ ≤ ((1 − ε)t_h + εq)/(εq) = 1 + (1 − ε)t_h/(εq) ≤ 1 + (1 − ε)C_max/ε. Here C_max = sup_y t_h(y)/q(y) < ∞,
because a Student-t with ν ≥ 1 decays at least as fast as the Cauchy q, and q has the larger scale. Tempering by
η ≤ 1 multiplies the log by η. As |y − μ_h|, |y − μ_h′| → ∞, both t's are o(q), so g_h/g_h′ → 1.
(ii) *G4.* Let p* be the true conditional density, q_r the fresh candidate's sequential predictive (contaminated),
and N̄_r the mixture null's sequential predictive, defined as the predictive of the joint mixture
(1/3)Σ_c Π_r g^c_r, which is itself a valid sequential predictor. Then

  log M_t = Σ_{r=u}^t η log(q_r/N̄_r) = η Σ log(q_r/p*_r) + η Σ log(p*_r/N̄_r).

- The first part: Z_t = Π (q_r/p*_r)^η satisfies E[Z_t | F_{t−1}] ≤ (E[q_r/p*_r | F_{t−1}])^η = 1 by Jensen. So Z is
  a non-negative supermartingale from the stopping time u, and Ville gives P(sup_t Z_t ≥ e^{τ′−ρ} | F_u) ≤ e^{−(τ′−ρ)}.
- The second part is η·Reg(N̄) ≤ Reg(N̄) ≤ min_c Reg(c) + log 3, since the joint mixture is at least 1/3 of each
  component's joint.
- The union of the two events gives the bound. The expected number of false spawns is summed over candidate starts,
  which number at most R_eff per calibration period.

(iii) *G5.* If on [u, t] the data are Gaussian with the active version's mean function f_v and an unknown variance
c·σ², then L_rel is the Bayes mixture over that variance with a conjugate inverse-gamma prior, and its regret
against the truth is ≤ ½log n + O(1) (one-parameter mixture regret) plus the regret from using the version's
posterior predictive instead of f_v.
- Worst case over θ* (THEORY-R2 §7.3), this is ≤ ½log det(I + Λ⁻¹G_{u:t}) + (θ* − m)ᵀΛ(θ* − m)/(2σ²). The
  Mahalanobis term has posterior expectation F/2, and the bound is loose.
- On average over θ* drawn from the version's posterior (Bayesian well-specification of the *mean* only), the
  expected regret equals the mutual information ½E log det(I + Λ⁻¹G_{u:t}) ≤ ½tr(Λ⁻¹G_{u:t}). For a mature version
  this is ≈ n·F/(2n_v).

Insert into (ii). ∎ This is a sketch for the unknown-variance case: the variance-misfit term of THEORY-R2 §7.3 is
replaced by the explicit IG mixture. A frequentist version with a fixed θ* keeps the worst-case term, so G5's
constant must be self-calibrated (§1.8).

**A.3 (G7).** Let z_t be the full hidden state and H_t = (o_1, a_1, …, o_t). Under policy π, the action density is
π(a_t | H_t, U_t), with U independent of everything else. By Bayes,

  P_π(z_t | H_t) ∝ P(z_1)·Π_s P(o_s | z_s)·P(z_{s+1} | z_s, a_s)·Π_s π(a_s | H_s).

The policy factors do not depend on z, so they cancel in the normalisation, and P_π(z_t | H_t) = P(z_t | H_t) for
every such π with positive density on the observed actions. Hence
P(o_{t+1} | H_t, a_t) = ∫P(o_{t+1} | z_{t+1})P(z_{t+1} | z_t, a_t)P(z_t | H_t) is policy-invariant (a).
For a truncation T(H_t), P_π(z_t | T(H_t)) = E_π[P(z_t | H_t) | T(H_t)] depends on π through the law of H_t given
T(H_t). The difference between two policies is ≤ E·TV of these posteriors, times the maximal effect of z on o_{t+1}
(b). ∎

---------------------------------------------------------------------------------------------------------------------

## Appendix B — references used (only items fetched this round or verified in `kb/`)

- Grünwald & van Ommen, *Inconsistency of Bayesian Inference for Misspecified Linear Models, and a Proposal for
  Repairing It*, arXiv 1412.3730 [PP; fetched 2026-12-08].
- Knoblauch, Jewson & Damoulas, *Doubly Robust Bayesian Inference for Non-Stationary Streaming Data with
  β-Divergences*, NeurIPS 2018, arXiv 1806.02261 [PR; fetched 2026-12-08].
- Ramdas, Grünwald, Vovk & Shafer, *Game-theoretic statistics and safe anytime-valid inference*, arXiv 2210.01948
  [PP; fetched 2026-12-08] (e-processes / Ville, background for G4).
- Adams & MacKay, *Bayesian Online Changepoint Detection*, arXiv 0710.3742 (`kb/papers_X2.jsonl`, verified).
- Peters, Bühlmann & Meinshausen, *Causal inference using invariant prediction*, arXiv 1501.01332
  (`kb/papers_C.jsonl`, verified).
- Milan et al., *The Forget-me-not Process*, NeurIPS 2016 (`kb/papers_dedup.jsonl`, verified): recurring-segment
  model pools with a regret bound, the closest guarantee class for reactivation.
- Liu et al., *Continual RL by Planning with Online World Models*, arXiv 2507.09177 (OA baseline; `kb`, verified).
- Gershman et al. 2010, latent-cause context learning, doi 10.1037/a0017808 (`kb/papers_X2.jsonl`, verified).

