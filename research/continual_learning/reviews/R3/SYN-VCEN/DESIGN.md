# SYN-VCEN — Versioned Compositional Evidence Network: the V0–V6 ladder made precise (Round 3 design)

Team SYN-VCEN (Round 3 synthesis, session 2, 2026-12-08). Brief: `reviews/R3/BRIEF.md`; operator hypothesis:
DIRECTIVE Part 5 §12–§23. The name VCEN asserts no novelty. This is a design and a set of pre-registered predictions,
not a result: nothing here has been run on a benchmark family (§5 was frozen before the only feasibility check, which
uses this team's own synthetic streams; `checks/`). The team built nothing in Rounds 1–2 and did **not** read the
competing Round-3 designs (SYN-MECH, SYN-SIMPLE, SYN-WILD). It also did not read any result file of RES-G, RES-F or
RES-E (only their PROGRESS notes and module docstrings), so the predictions are not fitted to them.

Evidence tags (README rule 5): [PR] [PP] [THM-src] [THM-ours] [EMP-src] [EMP-ours] [CODE file:line@commit] [HYP]
[PLANNED]. "Exact" is always qualified by its arithmetic (BRIEF / R2 SUMMARY cross-cutting conclusion 1):
**exact-R** (real or rational arithmetic), **bitwise** (bit-identical floats by construction), **tol** (float64,
within a stated tolerance), **approx** (iterative, sketched or sampled). Every protection statement says whether it
covers a **finite stored sample set**, a **region** of input space, or a **task distribution**. Oracle routing appears
only as a labelled diagnostic (ORACLE).

---------------------------------------------------------------------------------------------------------------------

## 0. The design in brief, and the adversarial verdict on its own ladder

**What VCEN is.** A learner whose persistent knowledge is a set of *versioned local mechanisms*. Each version is an
exactly solvable Bayesian linear model (Normal–Inverse-Gamma, NIG) over an *append-only, content-hashed* feature
registry. A version holds the sufficient statistics of exactly the evidence assigned to it, and its fitted weights are
persisted. Output channels ("slots") have their own version libraries, so versions compose across slots. A
**six-step assignment operator** (DIRECTIVE §15) decides for every incoming batch and slot whether the evidence
(1) reflects an observation-reliability change, (2) lies in a still-unexplored direction of the current version,
(3) is explained by an existing version (recurrence), (4) is a new regime, (5) needs a new feature family, or
(6) reveals that an old version was wrong. Routing at query time is a Bayes posterior over versions, computed only from
public observations: cue/context columns, history columns and usage counts. Higher rungs add learned routing (V2),
transactional feature admission with exact backfill (V3), protected neural residuals (V4), consolidation (V5) and
renewable exploratory capacity (V6).

**Two principles that are new relative to Round 1** (both derived from Round-2 evidence; tested in §5):
- **P-ICL/X3 unification** [HYP]. Evidence that lands in a direction where the current version's posterior is still wide
  is *rank growth inside the version* (the ICL expansion case). Evidence that contradicts a direction the version has
  already pinned down is a candidate *new version* (the X3 case). The Student-t posterior predictive of the NIG version
  separates the two automatically, because it carries zᵀΛ⁻¹z and a learned noise scale. A capacity-saturated version
  inflates its own noise estimate, so random facts beyond capacity (E-B2) do not look like a regime change. A
  well-fitted version (E-B6) does flag contradicting evidence.
- **"Do not version what you cannot route"** [THM-ours, corollary of RI Cor R1.2/R1.3]. A new version is admitted only
  if at least one legitimate inference channel can select it: query-side cue separation, or stream-history
  identification within a small fraction of the expected segment length. Otherwise the evidence stays in the current
  version, and the capacity shortfall is flagged for V3. An unroutable version cannot be selected end-to-end, so it
  only fragments evidence.

**The ladder** (precise definitions in §1.4; one rung, **V0+**, is inserted because without it every later gain would
be confounded with a change of substrate):

| rung | adds | verdict before any run [HYP, pre-registered in §5] |
|---|---|---|
| V0 | existing exact analytic baseline (RF ridge, `clr.analytic.AnalyticLearner`) | the reference |
| **V0+** | declared-schema registry (affine + RF + tensor/per-slot families), per-family evidence-optimal priors, NIG | **predicted largest single gain on E-B1, E-B3, E-B8, and not VCEN-specific** |
| V1 | per-slot version libraries + six-step assignment + generative (conjugate) routing + sealed snapshots | **worth it** on E-B4, E-B5, E-B6, E-B9, E-B10; neutral on compatible streams (must not hurt) |
| V2 | learned routing: transition/hazard posteriors, discriminative refinement router, merges, re-split, protected-routing mode | **marginal** (≤ +0.03) except E-B10 L5 and E-B5 with a declared history layout |
| V3 | transactional feature admission (certified-zero Case 1, archive backfill Case 2, frozen trained encoders) | **decisive on E-B7**; needed for schema-free structure discovery; costs an archive linear in experiences |
| V4 | protected sparse neural residuals (H2 integrity + H3 grad+disp projection) | **predicted not worth it**: finite-sample guarantee only, loses to a replay-trained, transactionally committed residual |
| V5 | transactional consolidation (merge / distil / retire; modes A/B/C) | worth it **only for memory** on long horizons (E-B8 ≥ h1000, E-B6 long); score-neutral elsewhere |
| V6 | renewable exploratory capacity | **predicted not worth it** for an analytic core (its plasticity loss is rank/capacity, which V3 addresses, not dormancy) |

**The most uncomfortable prediction for this design** (P12.2, P8.4): at matched *total* persistent memory, MLP +
reservoir replay beats every VCEN rung on E-B12. The two exceptions are budgets ≥ 256 KB *with* a declared schema, and
long streams where the raw stream outgrows the dense statistic. Dense per-version statistics cost 8·D²/2 bytes. They
are cheaper than raw data only once a version has seen more than ≈ D²/(2(d+k)) samples, and most bench streams are
shorter than that (§3.3).

---------------------------------------------------------------------------------------------------------------------

## 1. Architecture, state, learning operator, inference path

### 1.1 What the learner receives (and nothing else)

- Public training events `{"x", "y"}` in stream order (PROTOCOL §1, `clr.bench.contract`); `task_id = None`;
  `end_task` is never called. No boundaries, mechanism ids, regime labels or evaluator windows.
- `public_spec` = {in_dim, out_dim, kind} (`clr.evalx.episodes.public_spec`).
- Optionally a **declared schema** `L`, parsed from the family's `public_info["x_layout"]` and passed through the
  registered manifest kwargs. The schema partitions input columns into typed blocks: `x` (mechanism input),
  `e` (descriptor), `cue_j` (per-slot cue), `s`/`a` (state/action), `ctx` (context codes), `hist` (history).
  Families that declare one: E-B3 `[x(d), e(de)]`, E-B4 `[x_1..x_p, cue_1..cue_p]`, E-B8 `[x(d), e(M)]`,
  E-B9 `[s, a, ctx]`, E-B10 `[o, a, ctx, history]` [CODE src/clr/bench/eb0{3,4,8,9}*.py, eb10*.py public_info].
  The contract makes `public_info` legitimate up-front knowledge (`contract.py:16-19`); CAM likewise knows its own
  observation schema. **Every family with a schema is run twice, declared and schema-free.** Baselines receive the
  same schema in a fairness arm (B-RP-L, §5.0). E-B5 declares no layout, so its `history` level is schema-free only
  (the request to BENCH is Q-SYNVCEN-1).
- At query time: evaluation inputs only (mixed-context batches and single samples). The learner never sees targets
  or evaluator state. Stream history is available only as the learner's own record of past *training* events.

### 1.2 Persistent state (every item is counted in §3)

| symbol | object | representation (reused code) |
|---|---|---|
| R | **feature registry**: append-only list of feature families φ_1..φ_K; immutable, content-hashed identity (kind, version, schema, dims, support certificate, dependencies, parameter bytes); retired ids tombstoned | `clr.components.registry.FeatureRegistry` / `FeatureFamily` [CODE registry.py:77,276] |
| j = 1..J | **slots**: output-channel groups (default: one slot per output channel for regression with out_dim ≤ 8; one slot for classification); slot j sees the registry view z_j(x) (the families visible to it) | — |
| v ∈ V_j | **version** of slot j: NIG evidence E_v = (S_v = Σwzzᵀ, B_v = Σwzyᵀ, n_v = Σw, syy_v) over z_j, per-family prior precisions Λ0 = diag(λ_f), noise prior (a0, b0); persisted weights W_v (+ digest); evidence-id set (dedup) | `clr.components.evidence.LinearEvidence` (NIG, `accumulation="float64"|"exact"`) [CODE evidence.py:95] |
| C_v | **cue model** of version v: conjugate Normal–Inverse-Wishart statistics (n, Σc, Σccᵀ) of the context block c(x) (declared: e/cue/ctx/hist-derived columns; schema-free: all of x) | new (exact, additive) |
| Σ_v | **sealed snapshots** of v: list of (epoch, W_v^seal, closure digest); immutable | `clr.protect.guard.ProtectedComputation`, `closure.ClosureManifest` [CODE guard.py:68, closure.py:111] |
| F_j | **stream filter** of slot j: forward belief α_j(v, r) over (version, run length r ≤ R_max) + pending window of the last W_p raw events (fixed-lag commit) | new; the window is counted |
| U_j | **usage counts** n_v (Dirichlet) | — |
| T_j | (V2) **transition counts** N_j[u, v] over versions ∪ {new}; hazard posterior Beta(h_a, h_b) | new (conjugate) |
| G_j | (V2) **discriminative refinement router**: exact ridge classifier from query features g(x) to one-hot committed assignments | `LinearEvidence` with one-hot targets |
| A | (V3+) **archive** of raw (x, y, w, slot-version tags): `FullArchive` (mode B, exact backfill) / `ReservoirArchive` or `WindowBuffer` (mode C, approximate or certified-zero only); `HistoryEnvelope` (min/max per coordinate, always kept) | `clr.components.registry` [CODE registry.py:416-571] |
| Q_j | (V4+) **residual network** of slot j: ReLU MLP sites, Adam state, protected anchor sets P_j, site protectors | `clr.protect.constrained.TransactionalLearner` [CODE constrained.py:136] |
| X_j | (V6) **exploratory groups**: renewable silent units + one forgetting scratch version per slot | — |
| Λ | **ledger**: append-only transaction log (spawn, reuse, absorb, seal, merge, split, admit, retire, consolidate) with digests + out-of-band lineage ledger | `clr.protect.guard.append_ledger` |

### 1.3 Learning operator (common to V1–V6; V0/V0+ are the special case |V_j| = 1, no steps 1–6)

For each event (a batch of b public samples) and each slot j independently:

```
0. features z = z_j(x) from the registry (pure function of frozen family bytes).
1. Hypothesis log-likelihoods over the pending window (fixed lag L_f events), per sample i:
     reuse(v)      log t_{2a_v}(y_i | W_vᵀz_i, (b_v/a_v)(1 + z_iᵀΛ_v⁻¹z_i)) + log C_v(c_i)       for every v ∈ V_j
     new           prior predictive of a fresh version whose noise prior is centred on the MEDIAN noise
                   posterior of V_j (empirical Bayes; THEORY-R2 C1: a fixed prior 2-8x off the true noise scale
                   inflates false spawns 16-11,800x) + cue prior predictive
     reliability   current version cur with predictive scale x κ, κ ∈ {2, 4} (observation-reliability change)
     drift         current version re-fit on the window only, with forgetting γ_d = 0.98 (gradual drift)
   The change test uses a robust Student-t with ν = min(2a_v, 4) degrees of freedom (R2-ROUTE C6: Student-t(3) noise
   produced 20 false spawns under a Gaussian test).
2. Stream filter: sticky prior p(stay) = 1 - h, p(switch to existing u) = h·(1-β)·π(u), p(new) = h·β (V1: h, β fixed;
   V2: learned, §1.4); BOCPD run-length recursion truncated at R_max = 256; forward belief α_j.
3. Decide (fixed-lag smoothed posterior over the window), in the six-step order of DIRECTIVE §15:
   (1) reliability ≻ all others (Bayes factor ≥ e^τ_r)       -> assign to cur with weights w_i = 1/κ̂²
   (2) |residual| inside cur's predictive band with zᵀΛ⁻¹z > θ_u (unexplored direction)  -> assign to cur (rank growth)
   (3) some existing v ≠ cur dominates                       -> re-activate v (recurrence); assign
   (4) new dominates every alternative with BF ≥ e^τ over m_p consecutive committed events
       AND routable(new)                                      -> spawn v_new from the window's evidence
   (5) new dominates but NOT routable, or every hypothesis fails the PIT/mismatch test (LinearEvidence.mismatch)
                                                              -> assign to cur; flag "capacity" -> V3 admission (V≤2:
                                                                 recorded only)
   (6) (V2+) periodic re-split test of a version from its window/archive (Bayes factor of a two-segment split)
4. Commit: evidence ids deduplicated (EvidenceConflict on reuse of an id with different content), LinearEvidence
   propose/commit; W_v re-derived lazily at the next solve epoch (info-form Cholesky, float64; E-A1b: info form and
   Potter are the robust solvers down to λ = 1e-12); cue, usage and (V2) transition statistics updated.
5. Seal: when tr(S_v) has doubled since v's last snapshot AND v passes its mismatch test -> snapshot (W_v^seal +
   closure manifest), ledger entry. Snapshots per version: O(log n_v).
```

> **Post-registration amendments (§9; the §5 predictions are unchanged).** Feasibility checks 1/1b made three
> changes to this operator for Round 5:
> - **A1.** The "new" hypothesis must be the BOCPD run-length mixture, as step 2 says, never a per-batch prior
>   predictive.
> - **A2.** The drift alternative is removed from V1–V5 assignment; drift tracking moves to V6's scratch version.
> - **A3.** The reliability alternative is kept as an ablation only: it was never needed on the synthetic streams.

**routable(u)** holds if (R-a) the Bhattacharyya distance between C_u and the nearest existing cue model is
≥ log(1/ε_r), with ε_r = 0.2: by RI Thm Q3(b) a single query is then misrouted with probability ≤ e^{−D_B} ≤ ε_r.
It also holds if (R-b) the expected segment length 1/ĥ is ≥ 10 · log(1/ε)/D̂_B^pred(u, v*). Here D̂_B^pred is the
per-sample Bhattacharyya distance between the two versions' predictive laws on the window inputs, so stream
identification costs ≤ 10% of a segment (RI Thm Q3(c)). A version admitted only through (R-b) is marked
**stream-routable**: a single query reaches it only while the stream filter believes it is current, i.e. on recurrence.

### 1.3a Inference path (query x, no y)

For each slot j: posterior p_j(v | x) ∝ C_v(c(x)) · L_v(hist(x)) · π_j(v). C_v is the cue likelihood. L_v is the
version's predictive likelihood of the transitions in a declared history block (1 if none). The prior π_j has two
declared modes:
- **stream mode** (π = α_j marginalised over r): for queries about the *current* world state. Used for E-B6, E-B10 and
  CAM decisions.
- **independent mode** (π = usage Dirichlet mean): for i.i.d. queries from the stationary mixture. Used for E-B4, E-B5,
  E-B9. For compatible families (E-B1/2/3/7/8) a single version is expected, so the mode is irrelevant.

The mode is fixed per family in the registered manifest. A **mode-swap diagnostic arm** measures what a wrong mode
costs (P5.7). This is a declared deployment property, not privileged information. Using a *learned* mode would need
the query time offset, which the learner does not observe.

The posterior is truncated to its top-k_r = 3 versions; the others get exact zeros (RG Thm 4(c): retentive soft gating
needs exact zeros). Prediction: ŷ_j = Σ_v p_j(v | x) W_vᵀ z_j(x) (+ residual, V4+). For classification, the
mixture of one-hot ridge scores followed by argmax. `predict_uncertainty` returns the mixture's Student-t variance.
Each query is routed per sample: batch-mates are never used, so mixed-context batches and single queries take the
same code path. Bitwise batch invariance additionally needs canonical mode (§2, G0+.2).

### 1.4 The rungs, precisely

Each rung = previous rung + the listed additions. "Protected" = covered by a closure manifest (immutable, verified,
fail-closed); "may change" = mutable state; "versioned" = old versions/snapshots retained under a new identity.
Knobs are fixed per family before the run on tuning seed 100 with **≤ 4 configurations per learner, the same budget
for every baseline**.

**V0 — existing exact analytic baseline.** `clr.analytic.AnalyticLearner`: FeatureMap(ReLU, in_dim, D = 512) +
cumulative ridge (γ = 1, λ ∈ {1e-3, 0.1, 10} tuned), float64 Cholesky; exactly the calibration learner "ridge".
State: S (D×D), B (D×k), W, feature bytes. Operator: S += Σzzᵀ, B += Σzyᵀ, W = (S + λI)⁻¹B. Inference: Wᵀz(x).
Protected: nothing (the feature map is content-hashed, so a mismatch is detected at load). May change: S, B, W.
Versioned: nothing.

**V0+ — substrate (inserted rung).** One version per slot; no routing.
- Registry R_0 built from the schema: φ_aff = [x_block, 1]; φ_rf = ReLU/RFF features of x_block (D_rf); when an
  `e` block is declared, φ_⊗ = φ_rf′ ⊗ [e, 1] (D_rf′·(d_e+1), with a narrower D_rf′); per-slot block families
  φ_rf^(j)(x_j) when slot blocks are declared. Schema-free: φ_aff + φ_rf over all columns.
- NIG evidence per slot, with one prior precision λ_f per family chosen by **exact type-II maximum likelihood**: the
  NIG log marginal ½log|Λ0| − ½log|Λn| + a0 log b0 − a_n log b_n + log Γ(a_n) − log Γ(a0) − (n/2)log 2π is a function
  of (S, B, syy, n) only. It is maximised by coordinate ascent over a 9-point log grid λ_f ∈ [1e-10, 1e2], ≤ 3 sweeps,
  at every solve epoch. Because the selected prior is a function of the statistics, it can be revised exactly from the
  same statistics at any time (no data needed).
- Float64 info-form Cholesky by default; **canonical mode** (`accumulation="exact"`, canonical Cholesky and matmul,
  `clr.components.exact_sum`) for protected and E-B11 runs.
- Protected: registry families (content hash). May change: statistics, λ_f, W. Versioned: none.

**V1 — versioned contextual analytic mechanisms (generative routing).** V0+ plus:
- per-slot version libraries V_j, the six-step operator of §1.3 with **fixed** hazard h = 1/64, β = 0.5, τ = 10,
  τ_r = 5, m_p = 2, L_f = 2 events, W_p = 4 events;
- conjugate cue models C_v; usage counts; routability rule; sealed snapshots;
- inference by the closed-form posterior of §1.3a. No router parameter is trained: every routing quantity is a
  conjugate sufficient statistic of the evidence committed to a version.

Protected: sealed snapshots Σ_v (W^seal + the closure of their families). May change: active versions' statistics, W,
cue models, usage. Versioned: every version (never overwritten). Retired ids are tombstoned.

**V2 — V1 + learned task-agnostic routing.**
- (i) Learned transition structure: Dirichlet counts N_j[u, v] and the hazard posterior replace the fixed sticky
  prior (recurrence-aware: after C in ABCAB, A gets the mass).
- (ii) A discriminative refinement router G_j: an exact ridge classifier on query features g(x) (RF of the context
  block) predicting the committed version. It replaces C_v in the posterior when its exact leave-one-out accuracy on
  committed assignments exceeds that of the generative cue model; per slot, re-chosen at solve epochs.
- (iii) Exact Bayes-factor merges (statistics summed; log marginal of the sum vs the separate versions; τ_m = 10);
  both originals are kept as snapshots.
- (iv) A re-split test on the pending window (step 6).
- (v) An "ambiguous" output: if max_v p(v | x) < 0.6, the full mixture is returned and the query is flagged in
  diagnostics.
- (vi) **Protected-routing mode**, opt-in per capability: refinement routing (RG Thm 4(d)) with a frozen acceptance
  region A_j = {c : Mahalanobis distance to some sealed version's cue mean ≤ χ²_{d_c, 0.99}}. Inside A_j the old
  routing decision is frozen. Margin certificates as in §2.
- (vii) A learned tempering exponent per slot for the history and cue likelihoods, fitted by exact leave-one-out on
  committed assignments. It corrects over-confident misspecified likelihoods; history-likelihood routing itself is
  already part of V1 (§1.3a).

Protected: as V1, plus (in protected mode) the frozen acceptance region and router snapshot. May change: transition
counts, G_j. Versioned: router snapshots at seal epochs.

**V3 — V2 + learned feature expansion with exact backfill.** Driven by step-5 flags and by a periodic residual audit
(every 512 samples), the `clr.components.admission.AdmissionTransaction` (steps 1–7 of DIRECTIVE §13) [CODE
admission.py:107] is run on candidate families:
- (a) RF families on column subsets selected by the residual average gradient outer product (AGOP) of a small MLP
  fitted to the window residuals (X1 AEN-1 idea);
- (b) tensor families φ_rf(x_A) ⊗ [x_B, 1], where x_B is the set of **segment-constant columns** detected from the
  learner's own stream statistics (schema-free discovery of descriptors);
- (c) certified-zero gated bumps on regions outside the HistoryEnvelope box (Case 1);
- (d) frozen trained encoders: a 1-hidden-layer MLP (width 32–64, ≤ 200 Adam steps on archive residuals), frozen at
  admission, content-hashed, with training-evidence digest = archive digest.

Reconstruction of historical statistics:
- Case 1 (certified zero) is exact and needs no archive.
- Case 2 uses an exact backfill from FullArchive (mode B). Each version is expanded with its *own* evidence rows (the
  archive stores the version tag).
- Mode C uses an approximate Horvitz–Thompson reservoir backfill, labelled approximate and tainted forever.

Commit policy is **copy-on-write**. An expansion that would change a sealed or validated version's predictions on the
learner's own anchor reservoir by more than δ (normalised 0.005 mean / 0.02 worst, the §29 L3 thresholds) creates a
successor version v′ (parent v). The router treats v′ as the default and v stays as a snapshot. A family may also be
attached as a **gated residual** to a frozen base, which gives a region guarantee (G3.3).

Protected: sealed versions, admitted families. May change: active versions (expanded). Versioned: successors v′.

**V4 — V3 + protected sparse neural residuals.** Per slot one ReLU MLP residual r_j(x, onehot(v)), trained online with
Adam on y − ŷ_V3, inside `TransactionalLearner` with projection mode **"both"** (projected raw gradient *and*
committed displacement; R2-PROT C10: equally exact as "disp", final acc 0.48 vs 0.089), and:
- protected anchors = per sealed version a reservoir of ≤ 64 raw inputs;
- all write paths (weight decay, EMA, moments) through `CommittedState`/`TorchCommitGuard` (R2-PROT C6);
- the H2 integrity fixes (hash sealed banks in full, config, code, numpy dispatch; refuse dtype changes; no `assert`;
  checksummed save/load; R2-PROT_on_H2 §5);
- optional slot-protected (axis-aligned k-WTA) hidden layer for bitwise protection;
- exact re-imposition of anchor outputs every 500 commits (closed-form last-layer least-squares correction) against
  horizon drift (R2-PROT C7).

Prediction: Σ_v p(v | x)[W_vᵀz + r_j(x, onehot(v))].

**V5 — V4 + transactional consolidation** (DIRECTIVE §20), every T_c = 4,096 samples:
1. related versions are found by exact pairwise Bayes factors of summed statistics and by cue-model overlap;
2. the proposals are: merge (sum), *distil* (train a shared encoder family on the cluster's archive rows, admit it
   with backfill, re-express the versions with smaller per-version D), or *retire* versions dormant for ≥ T_r = 50
   segments;
3. evaluation on the learner's anchor reservoir and on novel-composition probes it can build from its own data;
4. commit only if the retention policy holds (δ above); the bytes saved are measured.

Modes: **A** (nothing deleted; growth unbounded), **B** (retired versions moved to a counted cold store; recoverable),
**C** (fixed budget; retired versions deleted; every deletion is counted as a potential irreversible-loss event, §11 H).

**V6 — V5 + renewable exploratory capacity.**
- (a) Renewable silent ReLU units in the V4 residual: the bias makes each unit exactly zero on every protected anchor
  (THEORY-R2 C11), and outgoing weights start at 0. They are re-drawn when dormant (ReDo τ-dormancy) or of low utility
  (CBP), task-agnostically.
- (b) One scratch version per slot with forgetting γ_e = 0.95, never sealed. It serves as a fast tracker and as a
  candidate generator for step 4.

Resets apply only to units absent from every protected closure (verified from the closure manifests).

**Planning (§22; orthogonal to rungs; V1+ on E-B10).** The per-variable version libraries form the world model. CEM-MPC
plans on the composed predictive, either with the posterior-mean model or, in the uncertainty-aware variant, with one
Thompson draw of version and weights per rollout. The planning budget is identical to the baselines (population ×
horizon × iterations of E-B10's `planning_budget`). Identification runs online from the agent's own transitions:
there is no exploratory window (R2-CAUSAL C8).

---------------------------------------------------------------------------------------------------------------------

## 2. Guarantees: exact assumptions, arithmetic, scope; Round-2 counterexamples survived and not

Notation: family letters A–H of DIRECTIVE §11 / `theory/FORGETTING_TAXONOMY.md` (TX). "Region" = every input of a set
with non-empty interior (or the whole space); "finite set" = stored samples only. A-DET = RG §3.1's determinism
assumption (operation order a function of shapes and environment only).

### 2.1 Guarantees by rung

**V0 / V0+**
- **G0.1 (B/C-opt; tol).** W_t = argmin_W Σ_i w_i‖y_i − Wᵀz_i‖² + Σ_f λ_f‖W_f‖² over the multiset of all observed
  data, for the fixed registry [THM-src: normal equations; X1 Thm 1 / RG Thm 3(a)]. In float64 with info-form Cholesky:
  - relative weight error ≈ c·κ(S + Λ0)·u. Observed ≤ 1e-10 for κ ≤ 2e7 (E-A1, 0/84 violations) and ≤ 1e-13 for
    λ ≥ 1e-6 (E-A1b, info form and Potter, float64) [EMP-ours, single team];
  - this equality is a tolerance, **not bitwise**, across orders or chunkings (C-R2NUM-4).

  Consequence: optimisation-induced forgetting F^opt (TX §2.1) is zero within tolerance. Nothing is guaranteed about
  capacity-induced interference (TX §2.2), averaging of conflicting regimes (RG Thm 3(d) E1, X3 T7) or per-task
  retention (RG Thm 3).
- **G0+.1 (bitwise; canonical mode).** With exact integer accumulation (`ExactLSStats`), canonical (fsum) Cholesky and
  canonical/exact matmul, the statistics, W and every prediction are bitwise identical:
  - under any order, chunking, merge tree or add/retract history of the same evidence multiset;
  - under any BLAS/LAPACK build and thread count;
  - for any query batch composition

  on any IEEE-754 binary64 platform [THM-ours, RES-G `exact_sum` docstring; tests/test_components.py]. Cost: ≈ 1 ms
  per sample at D = 64 (Python big integers), growing as D². This makes it a protected / audit mode, not a throughput
  mode [CODE exact_sum.py:1-40].
- **G0+.2 (prior selection).** The selected λ_f is a deterministic function of (S, B, syy, n), so it inherits G0.1
  (tol) and G0+.1 (bitwise). In float mode a grid tie at the last bit can flip the selection between orders. Such flips
  are logged, never hidden.
- **G0+.3 (E-B1 regime; exact-R).** If y = W*ᵀφ_aff(x) exactly (noise 0) and the RF family's prior precision is
  large, then as λ_aff → 0 the posterior mean on span{x_i} tends to the minimum-norm least-squares solution, which
  equals W* on the identifiable span [THM-src: ridge → pseudo-inverse]. Evidence maximisation drives λ_aff to the
  grid floor when the residual is 0. Scope: noise-free, realisable, float64 conditioning κ ≈ λ_max(S)/λ_floor.
- **G0.2 (Level 7; bitwise).** save → SIGKILL → fresh interpreter → load → predict reproduces outputs bitwise with the
  same binary and thread count (E-B11 calibration, ridge 3/3) [EMP-ours]. Under a *different* thread count,
  bitwise reproduction requires canonical mode (RET-G: LAPACK differs ≤ 6.1e-15 across thread counts).

**V1**
- **G1.1 (per version; tol, bitwise in canonical mode).** W_v equals the ridge/NIG posterior mean on exactly the
  evidence multiset assigned to v. **The partition itself is order-dependent**: online assignment is a greedy decision,
  and the same multiset in another order can yield another partition. This is the ForkLACE counterexample
  (C-R2CAP-7, C-R2CAUSAL-5), which applies to every online partitioner. Only the within-version statistics are
  order-invariant.
- **G1.2 (evidence integrity; bitwise in canonical mode).**
  - The same evidence id is never counted twice, and re-use of an id with different content raises EvidenceConflict.
  - Retraction is exact-R. In canonical mode it is also bitwise, because accumulation is a group (C-REPRO1-9:
    float-mode retraction differs in the last bits).
- **G1.3 (A; bitwise; REGION = the whole input space).** Let s be a sealed snapshot of version v, with closure
  Cl(s) = {W_s bytes; bytes and order of the families in s's view; predict-mode config; kernel source hashes; protocol
  (dtype, fixed evaluation chunk); environment (numpy SIMD dispatch, BLAS build, thread count, FTZ/DAZ)}. If A-DET
  holds and the closure manifest verifies, then x ↦ W_sᵀz(x) is bitwise unchanged **for every x**, for all later
  times and any number of later updates elsewhere [THM-src: RG Thm 1].
  - On an environment change the computation downgrades to "tolerance" only after a passing probe check; otherwise it
    refuses ("fail closed": `ProtectedComputation.serve`).
  - With the canonical matmul the computation is also invariant to batch composition and thread count.
- **G1.4 (E; no irreversible destruction of sealed capabilities).** Every sealed version's function is recoverable
  within recovery budget β = 0 samples by re-selecting its snapshot [THM-ours, immediate from G1.3]. This is
  recoverability (TX §2.7), **not** accessible-now retention. Accessible-now retention is bounded by routing (G1.6).
- **G1.5 (version allocation; Bayesian, approx).**
  - Under Bayesian well-specification of every hypothesis, the time-uniform false-spawn probability per start is
    ≤ e^{−(τ−ρ)} + P(sup Reg ≥ ρ) (X3 T4 as corrected in THEORY-R2 §7.3, C-THEORYR2-1). The run-length posterior
    integrates over window starts, so the data-chosen-start failure of X3 T3 (C-THEORYR2-2) is handled
    Bayesianly, not by a frequentist bound.
  - **No frequentist guarantee is claimed.** The reliability and drift alternatives (§1.3 step 1) target the known
    misspecification failures (noise-scale jumps, drift: C-R2CAUSAL-4/7). Their efficacy is an empirical question
    (`checks/`, P-predictions).
- **G1.6 (routing lower bounds hold; no upper bound claimed).** For any two incompatible versions whose query-channel
  and history laws coincide, the end-to-end summed excess is ≥ Δ (RI Thm R1). After every switch, misroutings are
  ≥ π_min(1 + ½/(e^{KL} − 1)) (RI Cor Q3.1). VCEN's end-to-end retention of a version is therefore at most
  P(route correct) (RI Cor R1.2). On a TV = 0 pair the closed-form posterior returns the prior mixture, i.e. the
  Bayes predictor for independent queries [THM-ours: the cue and history likelihoods are equal by assumption, so the
  posterior equals the prior].

**V2**
- **G2.1 (tol / bitwise in canonical mode).** Transition counts, hazard Beta, cue Normal–Inverse-Wishart statistics
  and ridge-router evidence are all additive. Given the assignments, the router state is therefore order-invariant.
  The assignments themselves are not (G1.1).
- **G2.2 (A; bitwise; REGION A_j) — protected-routing mode only.** In protected-routing mode, with frozen sealed
  snapshots and a frozen refinement router on its acceptance region A_j, end-to-end outputs for queries whose cue lies
  in A_j are bitwise unchanged by any later learning [THM-src: RG Thm 4(d)].
  - Price, stated in advance: a new regime whose cues fall inside A_j is served by old versions forever. RG E6
    measured 99% capture at mean separation 0.5 and 0% at 8 [EMP-ours, RET-G].
- **G2.3 (margin certificate; per query; float64).**
  - In the default Bayes-routing mode, a query's mixture weights are bitwise unchanged after a new version is added
    iff every new log-score is ≥ 36.7 nats below the maximum (RG Thm 4(c)), or the new version falls outside the
    top-k_r truncation (exact zeros).
  - The certified fraction is reported. Uncertified queries can change route (routing drift, family A on the closure
    module + router).
- **G2.4 (merge; exact-R, bitwise in canonical mode).** Merged statistics equal the sum, and the pre-merge versions
  are kept as snapshots, so a merge is reversible.
  - Evidence that was *mis-assigned* (C-R2ROUTE-4: one version absorbing two mechanisms without any merge) can be
    re-split only from raw rows: the pending window in V2, the archive in V3+. In V1–V2 the re-split is therefore
    limited to the last W_p events (D-R2ROUTE-2 stays partially open).

**V3**
- **G3.1 (Case 1; exact-R, bitwise in canonical mode).** If a new family is certified zero on the HistoryEnvelope box
  B_H, then zero-filling its historical cross-statistics equals accumulating them from the start [THM-src: X1 Prop 3;
  C-REPRO1-10 reproduced bitwise]. Certification is by gate construction (`FeatureFamily.certified_zero_on`).
- **G3.2 (Case 2; tol).**
  - Exact backfill from a complete FullArchive equals a from-scratch learner on the expanded registry, within
    float64 tolerance (C-REPRO1-10: ≤ 1.5e-13). The archive's consistency (it reproduces S_xx) is checked before
    admission.
  - Approximate backfill (reservoir) is labelled approximate and taints every later "exact" claim of that version.
  - An expanded statistic that is not positive definite is rejected, never solved by CG (C-R2NUM-6).
- **G3.3 (A; bitwise up to the sign of exact zeros; REGION B_H).** A family certified zero on B_H and attached as a
  *gated residual* to a frozen base version leaves the output bitwise unchanged for **every** x ∈ B_H, not only for
  stored samples [THM-src: RG Lemma Z + Thm 1]. This is the only region-level retention guarantee available to *new
  nonlinear knowledge*, and it is possible only because that knowledge lives outside B_H.
- **G3.4 (impossibility, stated as a design constraint; THM-ours from X1 Prop 3, RG Thm 2(a) and Thm 4(e)).** In a
  fixed registry, new learning on inputs inside the historical support and bitwise retention of the old function on
  those inputs are mutually exclusive unless the new learning is a function of a legitimate context that separates
  them. VCEN therefore offers, per expansion, exactly three outcomes:
  - (i) a joint re-solve: statistical revision, tol-equal to joint ridge, no retention guarantee. C-R2GEN-3 measured
    0–14% of old tasks worse after log-mode admissions;
  - (ii) copy-on-write: the old version is kept as a snapshot (G1.3/G1.4), and the new one must win the routing;
  - (iii) a gated residual: a region guarantee (G3.3), but no learning inside B_H.

**V4**
- **G4.1 (A on a FINITE set; exact-R; tol in float64).** Projecting the gradient and the committed Adam displacement
  onto the annihilator of each site's protected inputs leaves every protected anchor's output unchanged in exact
  arithmetic, at any step size [THM-src: H3 Thm A1, RG Thm 2; C-REPRO1-6: 20/20 in rational arithmetic]. In float64
  the drift is ≤ 1e-12 relative (C-REPRO1-7), but grows with the number of commits (1.1e-9 after 5,000 futile
  commits, C-R2PROT-7). Periodic exact re-imposition restores tol-level anchor outputs; this is not bitwise.
- **Nothing off the anchors**: off-probe inputs 0.05 away drift 0.15–0.84 (C-REPRO1-7), and worst-task fresh-sample
  loss is 13–35 points (H3). The guarantee is family A on a finite set, never family C.
- **G4.2 (closure integrity).** Every write path goes through CommittedState/TorchCommitGuard (decay, EMA, moments)
  and closure manifests cover the full read path (C-R2PROT-1/5/6 fixed by construction) [CODE bank.py:104,173].

**V5**
- **G5.1.** A consolidation commits only if the learner's own retention policy passes on its anchor reservoir. This
  is empirical, finite-sample and dev-only; it says nothing about sealed evaluation.
- **G5.2 (E).** Mode B: every pre-consolidation version stays recoverable within β = re-selection from cold storage
  (counted bytes). Mode C: retirements are deletions, each counted as a potential irreversible-destruction event
  (TX §2.8) with its trial count (family H). Mode A: G1.4 for everything, with unbounded growth.

**V6.** No guarantee beyond G1.3/G4.1: resets touch only units outside every protected closure (manifest check).

**What VCEN never guarantees** (so it is never claimed): per-task retention on fresh samples (family C) for any
version that is still receiving evidence; correct routing; correct version allocation; causal identification
(versions are predictive conditionals: with a hidden common cause and the agent's own policy, spurious parents appear,
C-R2CAUSAL-6); any statistical reliability beyond the rule-of-three bound (§11 H). "Zero forgetting" is never
asserted. The strongest true statements are G1.3/G1.4/G2.2/G3.3. They are integrity and recoverability guarantees
(families A and E), on the whole input space or on a certified region.

### 2.2 Round-2 counterexamples: which VCEN survives

| counterexample (source) | VCEN status | how / why not |
|---|---|---|
| float order / merge not bitwise (C-R2NUM-4, C-REPRO1-9) | survives in canonical mode; tol in float mode, stated | G0+.1 |
| pruning + lazy materialisation resurrects features (C-R2NUM-5) | survives | registry tombstones; no lazy zero-history re-materialisation |
| indefinite evidence after inexact admission, CG reports success (C-R2NUM-6/7) | survives | PD check + direct Cholesky (`SolverError`, `SolverNotConverged`); no unchecked CG |
| protected W re-solved on load (C-R2NUM-10, C-R2PROT-9) | survives | W persisted + digest; families stored as bytes, never regenerated |
| near-hyperplane routing flips with batching (C-R2NUM-13) | survives in canonical mode; float mode can differ ≤ 1e-15 (evalx smoke: analytic single vs mixed 8.9e-16) | per-sample posterior, no hard hyperplanes; margin certificate G2.3 |
| ForkLACE partition order-dependence (C-R2CAP-7, C-R2CAUSAL-5, C-THEORYR2-10) | **does not survive** (any online partitioner) | stated in G1.1; reported as partition-stability metric (ARI across shuffled replicate streams) |
| contexts freeze, plasticity lost on never-recurring regimes (C-R2CAP-5) | partially | V1–V4 do not cap versions (growth linear in never-recurring regimes; §3); V5 mode C caps by retiring dormant versions — plasticity kept, recoverability lost (counted) |
| routed protected stores 4–63× less efficient than a dict; task-level protection freezes memory (C-R2CAP-8/9) | not applicable by design | VCEN never stores facts by protected routing cells; on E-B2 VCEN is predicted to have no advantage (P2.x) |
| noise-reliability change → spurious forks; partial changes averaged (C-R2CAUSAL-4) | partially | reliability alternative (step 1); per-channel slots version channel-confined changes; changes confined to a subset of *cells within one channel* are still averaged |
| greedy promotion misses synergy / derived variables (C-R2CAUSAL-2) | partially (V3 only) | trained-encoder candidate families (d) can represent parity-like targets; RF subsets cannot reliably |
| hidden confounder → spurious parents (C-R2CAUSAL-6) | **does not survive** | VCEN learns predictive conditionals; no causal claim; planning under the agent's own policy inherits the bias |
| noise-scale jump → duplicate version; drift → chain of versions (C-R2CAUSAL-7) | targeted; untested | reliability and drift hypotheses; `checks/` + P-predictions |
| oracle context-pure windows inflate X3 (C-R2ROUTE-1/2/3, C-R2CAUSAL-8) | survives | no windows; per-sample online routing; mixed batches use no batch-mates |
| one version absorbs two mechanisms; duplicates (C-R2ROUTE-4, C-R2CAUSAL-9) | partially | re-split on window (V2), from archive (V3); mechanism recovery reported as per-slot ARI, never as a count |
| confident misidentification on TV = 0 windows (C-R2ROUTE-5) | survives by construction | closed-form posterior over full predictive laws stays at the prior when the laws coincide (G1.6) |
| heavy tails → false spawns (C-R2ROUTE-6) | partially | robust Student-t (ν ≤ 4) change test; untested at Student-t(1-2) |
| boundary-trained router; x-only router at chance on conflicts; no unknown-context output (C-R2ROUTE-10/11/13) | survives the first and third; the second is an impossibility (RI Cor R1.3) VCEN respects | no boundaries; cue/history channels; "new" hypothesis = unknown-context output |
| replay at true matched memory beats the exact design (C-R2ROUTE-14) | **predicted not to survive at small budgets** | every byte counted (archive, router, snapshots, statistics); P12.x |
| digest misses closure; env change undetected; unchecksummed state (C-R2PROT-1/2/5) | survives | ClosureManifest (value, config, code, protocol, env) + `clr.verify.save_state`; fail-closed |
| EMA / decay secondary write paths (C-R2PROT-6) | survives (V4) | TorchCommitGuard on committed state |
| horizon-dependent projection drift (C-R2PROT-7) | partially (V4) | periodic exact re-imposition; tol, not bitwise |
| argmax routing needs a margin (C-R2PROT-8) | survives | G2.3 certificates; top-k exact zeros |
| "disp"-only projection kills plasticity (C-R2PROT-10) | survives (V4) | "both" projection |
| local ledgers degrade off-support; joint families fail on novel combinations (C-R2GEN-1/2) | partially | global RF / tensor / per-slot factorised families instead of tiles; decomposition discovery schema-free is V3's open job (Q-R2GEN-1) |
| slot-memory function class is the bottleneck (C-R2GEN-6/7) | not applicable | no slot-memory substrate |
| same input, different target (RG Thm 3(d) E1, Thm 4(e)) | survives as far as possible | versioned only when routable; otherwise averaged = Bayes for the observable information |
| router re-fit re-routes old inputs (RG Thm 4(b), E6 39.5%) | partially | conjugate router accumulates (no re-fit) but new versions shift posteriors: routing drift reported; protected-routing mode (G2.2) for capabilities that need it |
| off-probe drift of projected nets (C-REPRO1-7) | **does not survive** in V4 | V4's guarantee is finite-set only; reason for the "not worth it" verdict |
| BENCH: ridge loses late low-energy directions (E-B1) | predicted to survive (V0+) | evidence-optimal per-family priors (G0+.3) |
| BENCH: negative transfer of cumulative ridge (E-B9) | predicted to survive (V1) | few-shot evidence either re-selects existing per-variable versions or founds a fresh version (fresh-learner behaviour) |
| BENCH: replay ≥ dense ridge at matched memory (E-B12) | **predicted not to survive** except ≥ 256 KB with a declared schema | §3.3 byte arithmetic |

---------------------------------------------------------------------------------------------------------------------

## 3. Persistent memory and active compute (all state counted)

### 3.1 Symbols

| symbol | meaning |
|---|---|
| N | experiences (samples) |
| T | segments / task shifts |
| J | slots |
| M_j, M = Σ_j M_j | versions of slot j, total versions |
| D_j | feature width seen by slot j |
| k_j | outputs of slot j |
| d, d_c | input dimension, context-block dimension |
| W_p | pending-window events |
| b | batch size |
| R_max | run-length truncation |
| Σ̄ | snapshots per version: O(log₂ n_v) |
| A | archive rows |
| P | protected anchors |
| H | residual width |
| K_f | registered families |

Float64 bytes. Canonical (exact) mode stores Python big integers, typically 3–10× larger per entry; it is reported
separately.

### 3.2 Formulas (persistent bytes; per-sample training compute; per-query inference compute)

| rung | persistent bytes (added to the previous rung) | training compute per sample | inference per query |
|---|---|---|---|
| V0 | 8[D(D+1)/2 + Dk + k + 1] + 8Dk (W) + 8D(d+1) (RF bytes) | O(D²) rank-1 + amortised O(D³/3) per solve epoch | O(Dd + Dk) |
| V0+ | same with D = Σ_f D_f (tensor family: D_rf′(d_e+1)); per slot | same + O(9·K_f) log-det evaluations per epoch (amortised) | same |
| V1 | Σ_j M_j[8(D_j(D_j+1)/2 + 2D_jk_j + k_j + 1) + 8(d_c(d_c+1)/2 + d_c + 2) + Σ̄·8D_jk_j] + J·8W_p·b(d+k) + J·8M_jR_max (filter) + ledger (~100 B per transaction) | **O(Σ_j M_j D_j²)** (each version's predictive variance zᵀΛ⁻¹z) + O(Σ_j M_j d_c²) + O(Σ_j M_j R_max) | O(Σ_j M_j(D_jk_j + d_c²)) (means; + M_jD_j² for uncertainty) |
| V2 | + Σ_j 8(M_j+1)² + Σ_j 8(d_g(d_g+1)/2 + d_gM_j) (router evidence) + router snapshots | + O(M_j²) + O(d_g²) | + O(d_gM_j) |
| V3 | + 8A(d + k + 2) (archive incl. weight and version tag; **A = N for exact Case-2 backfill**) + 16d (envelope) + admitted families' bytes | + amortised admission: O(A·D_new·(D_j + D_new)) backfill per expanded version; O(W_p·b·D_cand²) candidate evaluation | + O(D_new) per admitted family |
| V4 | + Σ_j 3·8·params(r_j) (weights + Adam m, v) + Σ_l 8d_lr_l (protector bases) + 8P(d + k) (anchors are raw inputs) | + O(params(r_j)) fwd/bwd + O(Σ_l d_lr_l) projection | + O(params(r_j)) |
| V5 | A: never decreases. B: + cold store (retired statistics + snapshots), never decreases. C: ≤ budget B by construction | + periodic O(M_j² D_j³) Bayes factors (amortised over T_c) | — |
| V6 | + 16H (utility/dormancy traces) + one scratch version per slot | + O(H) | — |

**Growth law.**
- V0/V0+ are constant in N, T, and so is every active version.
- V1–V4 grow by one version per *routable* regime discovered: linear in the number of distinct regimes per slot,
  Σ_j M_j, not in T, **if** allocation is correct. They grow linearly in T on never-recurring regime streams
  (C-R2CAP-5's case), and with log₂ n_v snapshots per version.
- **V3 with exact Case-2 backfill grows linearly in N** (the archive). Exact backfill of a feature active on the past
  needs the past (X1 Prop 3, G3.4). Bounded memory with expansion is possible only through Case 1 (certified-zero,
  i.e. new-region knowledge) or through approximation (mode C).

So VCEN can satisfy Level 5 (§29: growth tracks mechanism complexity) only in V1/V2 without V3, or in V3 mode C with
explicitly measured approximation. A design that is at once exact-expanding, bounded and plastic is not on offer.

### 3.3 Worked numbers at bench scale, and the replay break-even

A version's dense statistic costs ≈ 4D² bytes. A raw archive row costs 8(d + k + 2) bytes. The statistic is cheaper
than the raw rows it summarises only after n* ≈ D(D+1)/(2(d + k + 2)) rows.

| setting | per-version bytes | total VCEN statistics | raw stream bytes | replay (calibration) bytes |
|---|---|---|---|---|
| E-B4 calib, declared (per-slot D_j = 4 + 48 RFF, cue 4-d), ≈ 18 versions | 13.7 KB | 246 KB | 492 KB | 341 KB |
| E-B4 calib, schema-free (D = 22 + 256 per channel), ≈ 18 versions | 326 KB | 5.86 MB | 492 KB | 341 KB |
| E-B5 (D = 5 + 128), 2 versions | 78 KB | 156 KB | 336 KB | 235–346 KB |
| E-B6 (D = 5 + 128), 2 slots × 3 versions | 78 KB | 466 KB | ≈ 230 KB (4,800 × 6) | 241 KB |
| E-B8 h1000, declared tensor (128·15 + 133 = 2,053) | 16.9 MB | 16.9 MB | 4.9 MB | 313 KB |
| E-B8 h10000, declared tensor (128·23 + 133 = 3,077) | 37.9 MB | 37.9 MB | 69.1 MB | 357 KB |
| E-B9 calib, declared (per variable D = 9 + 64, cue 3-d), ≈ 6 × 6 versions | 25 KB | ≈ 0.9 MB | 1.84 MB | 385 KB |

Break-even rows n*: 53 at D = 52 (d = 21); 1,492 at D = 278; 4,529 at D = 512 (the calibration ridge on E-B1-like
inputs).

**Consequences** [THM-ours, arithmetic; predictions in §5]:
1. On every short bench stream the raw stream is within a factor of ~2 of the declared-schema VCEN statistics. Under
   no schema, or at D ≥ 256, it is *smaller* than them. "Statistics instead of data" saves memory only on long streams
   (E-B8 h10000; CAM's lifetime) or with small per-version D.
2. At E-B12 budgets, the declared-schema E-B4 VCEN with 18 versions fits D_j ≤ 1 at 16 KB (infeasible: excluded),
   D_j ≤ 20 at 64 KB, 52 at 256 KB, 113 at 1 MB and 234 at 4 MB. Replay at those budgets keeps 77 / 409 / 1,830 /
   7,706 / 31,596 samples (calibration table §4).
3. Exact mode costs ≈ 0.7 / 4.3 / 18.6 ms per sample per version at D = 52 / 133 / 278 (scaled from the measured
   ≈ 1 ms at D = 64). It is affordable only for protected snapshots and E-B11 audits.

### 3.4 Compute budget per rung (one thread; estimates [HYP], §6 gives the plan)

- V1 at bench scale: M_j ≤ 20, D_j ≤ 300, so per sample ≤ 20·300² ≈ 2·10⁶ flops. E-B5 (6,000 samples) takes
  ≈ 10 s. E-B4/E-B6/E-B9 take ≤ 1 min per cell.
- E-B8 h10000 with the tensor family: 320,000 rank-1 updates of a 3,077² matrix ≈ 3·10¹² flops, ≈ 15–30 min per
  cell.
- The per-version predictive variance is the dominant V1 cost. At M_j > 50 it should be replaced by mean-only
  hypothesis screening (top-5 by mean residual, then full predictive). This is an approximation of the hypothesis
  test only, never of the evidence.

---------------------------------------------------------------------------------------------------------------------

## 4. Routing: what the learner receives, what it computes, and what it cannot do

### 4.1 Inputs to routing (legitimate only, RI §6.1)

At training time, routing uses the learner's own record of past public events (stream order), the current batch's
x and y, and the declared schema. At query time it uses the query's own x: its cue/ctx/e columns and its declared
history block. It never uses batch-mates. The prior comes from the stream filter (stream mode) or the usage counts
(independent mode).

Never used: task ids, boundaries, `end_task`, evaluator windows, generator seeds, `private`, batch composition. An
ORACLE arm (the evaluator supplies κ_t) is run as a labelled diagnostic only. The per-regime report follows RI §6.3:
R_e2e, R_or (ORACLE), R_best (best existing version per query), the routing confusion matrix for single and mixed
queries, routing drift, and the information lower bound min(π)(1 − TV̂).

### 4.2 Behaviour by information regime

| regime (RI) | VCEN behaviour | bound it meets |
|---|---|---|
| distinguishing cue on every query (E-B4, E-B5 observable/noisy, E-B9 codes) | cue posterior; per-sample, batch-invariant | Bayes routing accuracy from one cue (`private["bayes_routing_acc"]`) is the ceiling: misrouting ≥ min(π)(1 − TV) |
| cue sometimes missing (E-B5 missing) | cue when present; otherwise the prior mixture (independent mode) | Bayes = mixture on cue-less queries |
| regime visible only in action-outcome history (E-B5 history, E-B10 L2/L4/L5) | history-likelihood routing if the history layout is declared; otherwise only what G_j (V2) can learn from raw columns | ≥ ½e^{−W·KL} per pair (RI Thm Q3) with W = history length |
| regime visible only in the stream (E-B6 no cue) | stream filter; queries answered for the *current* regime (stream mode); old regimes are reachable on recurrence only | misroutings ≥ π_min(1 + ½/(e^{KL} − 1)) per switch (RI Cor Q3.1); detection delay ≥ log(1/(2(α+β)))/KL (RI Thm Q5) |
| indistinguishable (E-B5 indistinguishable; RI leak pairs) | the posterior equals the prior; prediction = usage-weighted mixture = Bayes | e_k + e_k′ ≥ 1 (RI Thm R1); VCEN must not beat Bayes (leak control) |
| agreement on the visited support, disagreement off it (RI Cor R1.4) | merge is Bayes-optimal for the current behaviour; V2 keeps merges reversible (snapshots); a planner may choose exploratory actions (Lemma Q2(iv)) | none beyond RI |

### 4.3 Why V1 routing is "generative" and V2's increment is narrow [HYP]

V1's routing quantities (cue NIW, predictive likelihoods, usage) are the exact Bayes posterior *under VCEN's own
model*. V2 can improve on V1 only where (a) the generative cue model is misspecified (multimodal or non-Gaussian cues,
e.g. E-B5 missing's [κ·m, m] mixture), (b) the temporal structure matters for priors (recurrence order in ABCAB, sparse
recurring shifts in E-B10 L5), or (c) a declared history block must be parsed. Nothing in the calibration suggests
that (a) or (b) carries more than a few points on the bench families. Hence the "marginal" verdict (P-NW1), which a
≥ 0.03 gain of V2 over V1 on ≥ 2 families refutes.

### 4.4 Single-example and mixed-batch inference

Routing is per sample and never reads batch-mates, so the mixed-batch and single-sample paths are the same function
of (x, state). In float mode, outputs may differ in the last bits through BLAS blocking. The evalx smoke test
measured 8.9e-16 for the analytic learner. In canonical mode the canonical matmul with a fixed evaluation chunk makes
them bitwise equal. Both are reported, never conflated (§11 B).

---------------------------------------------------------------------------------------------------------------------

## 5. Pre-registered predictions (frozen before any feasibility check; sha256 of §5 recorded in PROGRESS.md)

### 5.0 Protocol for judging these predictions

- **Learners.**
  - VCEN rungs V0, V0+, V1, V2, V3, each in a **declared** arm (schema from `public_info["x_layout"]`) where the
    family declares one, and a **schema-free** arm.
  - V4, V5 and V6 run only where a "not worth it" (NW) prediction names them.
- **Baselines** (paired, same seeds and events; tuning on seed 100 with ≤ 4 configurations each, as for VCEN):
  - **B-RF**: RF ridge, the calibration "ridge" (= V0);
  - **B-RP**: MLP 128-128 + reservoir replay (1,000), the calibration "replay";
  - **B-DER**: DER++ (`clr.neural` key `derpp`), same buffer;
  - **B-R1**: the best Round-1 proposal for the family, named per family. It is reported as "not run" if the Round-5
    team cannot port it to `clr.evalx`; it is never substituted;
  - **B-RP-L**: the fairness arm. B-RP given the same declared schema: per-slot input blocks feed per-slot
    sub-networks; a declared `e`/`ctx` block enters multiplicatively (hidden ⊙ linear(e));
  - **B-KNN**: kNN over the raw stream at equal bytes, a reference from R2-CAP;
  - **ORACLE**: VCEN with evaluator-supplied regime; diagnostic only.
- **Evaluation.**
  - Run through `clr.evalx`. The confirmatory test uses **5 sealed seeds**; dev seeds {0, 1, 2} are for development
    only.
  - Metric names follow `clr.bench.calibrate` (final_mean = mean dev_anchor/sealed score over valid trained
    capabilities after the last event; family diagnostics as defined there) or the evaluator's §11 metrics.
  - Calibration numbers quoted below are dev-seed context only, never the comparison itself.
- **Decision rule** (95% t-intervals over sealed seeds; paired for comparisons):
  - absolute claim "m ≥ θ": supported if the interval's lower bound is ≥ θ − 0.02 and the mean is ≥ θ; refuted if
    the upper bound is < θ;
  - comparative claim "m_A ≥ m_B + δ": supported if mean(A − B) ≥ δ and the lower bound is > 0; refuted if the upper
    bound of (A − B) is < δ;
  - band claim "|m_A − m_B| ≤ δ": supported if the interval lies inside [−δ, δ]; refuted if it lies entirely outside;
  - everything else is **inconclusive**, and is reported as such.

### 5.1 E-B1 — exact compatible learning (B-R1: ICL, best of hard/relaxed variants in `src/clr/icl`)

| id | arm / rung | prediction | refutation | §29 |
|---|---|---|---|---|
| P1.1 | V0+ (schema-free: affine + RF, evidence λ), calib | low_energy_final_mean ≥ 0.90 (B-RF −0.324, B-RP −1.000 in calibration); low_energy_unit_probe_mean ≥ 0.90 | upper bound < 0.90 | L2, L3 |
| P1.2 | V0+, calib | ordinary_final_mean ≥ 0.99; span_final ≥ 0.95 (B-RF 0.742); forgetting_max ≤ 0.02 | any upper bound below its threshold (forgetting: lower bound > 0.02) | L3 |
| P1.3 | V1, V2, calib + full | exactly 1 version per slot in every seed; all metrics within ±0.01 of V0+ | any seed with ≥ 2 versions **and** span_final below V0+ by > 0.01 | — (must not hurt) |
| P1.4 | V0+, hard_noise | low_energy_final_mean ≥ B-RF − 0.02; ordinary_final_mean ≥ 0.98 | paired upper bound < −0.02 | L3 |
| P1.5 | V0+ vs ICL | calib: ≥ ICL − 0.02 on span_final; hard_noise: ≥ ICL + 0.10 on ordinary_final_mean (hard constraints conflict under noise) | interval of the difference entirely below the margin | — |

### 5.2 E-B2 — independent information capacity (B-R1: H1 dense exact HDAM at equal bytes)

| id | arm / rung | prediction | refutation | §29 |
|---|---|---|---|---|
| P2.1 | V0+ vs B-RF at equal D | \|Δ final_mean\| ≤ 0.03 (no structural capacity gain) | interval outside ±0.03 | — |
| P2.2 | V1, V2 | ≤ 2 versions per seed (saturation inflates the noise estimate instead of triggering spawns); \|V1 − V0+\| ≤ 0.03 | ≥ 3 versions in any seed, or V1 < V0+ by > 0.03 | — |
| P2.3 | all VCEN vs B-KNN at equal bytes | B-KNN ≥ best VCEN + 0.20 (VCEN is not a fact store) | difference interval entirely below 0.20 | — |
| P2.4 | V0+ vs H1 dense (equal bytes) | \|Δ\| ≤ 0.03 (same capacity law: rank ≤ D per output) | interval outside ±0.03 | — |

### 5.3 E-B3 — generalisation under protected updates (B-R1: H3 with "both" projection, plus X1 AEN if ported)

| id | arm / rung | prediction | refutation | §29 |
|---|---|---|---|---|
| P3.1 | V0+ declared (tensor φ_rf′(x) ⊗ [e, 1]) | fresh final_mean ≥ 0.93 (B-RF 0.867); boundary ≥ 0.85 (B-RF 0.741); unseen_region ≥ 0.55 (B-RF 0.457); novel_zero_shot ≥ 0.75 (B-RF 0.510, B-RP 0.398) | any upper bound below its threshold | L3, L4 |
| P3.2 | V0+ declared | forgetting_max ≤ 0.08 (B-RF 0.164); forgetting_mean ≤ 0.02; protected − fresh gap ≤ 0.04 (B-RF 0.067) | lower bound above the threshold | L3 (not the §29 0.02 worst-task target) |
| P3.3 | V0+ schema-free | \|novel_zero_shot − B-RF\| ≤ 0.05 (without the tensor family, nothing to compose with) | interval outside ±0.05 | — |
| P3.4 | V3 schema-free | the segment-constant-column tensor family is admitted in ≥ 4/5 seeds within the first 50% of events; novel_zero_shot ≥ 0.65 | < 3/5 seeds admit it, or upper bound < 0.65 | L4 (learned structure) |
| P3.5 | V1, V2 declared | ≤ 2 versions per seed; within ±0.02 of V0+ on fresh, boundary and novel | ≥ 3 versions in any seed with a loss > 0.02 | — |
| P3.6 | V0+ declared vs H3-both | ≥ +0.15 on fresh, boundary and novel_zero_shot | any difference interval entirely below +0.15 | — |
| P3.7 | V4 vs V3 (both declared) | protected split ≥ 0.99 for V4 (anchors tol-exact), but fresh, boundary and unseen_region ≤ V3 + 0.02 (NW2) | V4 − V3 lower bound > +0.02 on any of the three | L1 (finite set) only |

### 5.4 E-B4 — hidden recurring mechanisms (B-R1: X3 VFML, online, no evaluator window)

| id | arm / rung | prediction | refutation | §29 |
|---|---|---|---|---|
| P4.1 | V1 declared (per-slot block features, cue NIW) | final_mean ≥ 0.75 (Bayes ceiling 0.899; B-RF 0.577; B-RP 0.616); novel_comp_mean ≥ 0.55 (B-RF 0.069; B-RP 0.067); forgetting_max ≤ 0.10, forgetting_mean ≤ 0.02 | any upper bound below its threshold (forgetting: lower bound above) | L3, L4 |
| P4.2 | V1 declared | 0.20 ≤ novelslot_mean ≤ novel_comp_mean − 0.15 (B −0.26 / −0.21): per-slot libraries **do not** transfer a mechanism to a slot where it was never trained; the untrained slot falls back to the prior predictive | novelslot ≥ novel_comp − 0.05 (cross-slot transfer would contradict the design's own account) or upper bound < 0.20 | stated limit |
| P4.3 | V1 declared | total versions ∈ [P_used − 2, P_used + 4], where P_used = number of distinct trained (slot, mechanism) pairs (`private["slot_mech_pairs"]`); **not** K; per-slot ARI(version, true mechanism) ≥ 0.8 | outside the band in ≥ 3/5 seeds, or ARI upper bound < 0.8 | L5 (growth tracks pairs, not tasks: 40 tasks → ≈ P_used) |
| P4.4 | V1 − V0+ (declared) | ≥ +0.15 on final_mean (versioning, not the substrate, carries E-B4) | difference upper bound < 0.15 | — |
| P4.5 | V2 − V1 (declared) | ≤ +0.03 (NW1) | lower bound > +0.03 | — |
| P4.6 | V1 schema-free (per-channel versions, RF over all inputs) | final_mean ≥ 0.65; novel_comp_mean ≥ 0.40 | upper bound below either | L4 |
| P4.7 | no_cue control | every VCEN arm ≤ Bayes (−0.002) + interval half-width, and ≥ B-RF | a mean above Bayes + half-width = leak flag | control |
| P4.8 | **fairness**: B-RP-L vs V1 declared | B-RP-L closes ≥ 50% of the novel_comp gap between B-RP and V1. **VCEN's own added-value claim**: V1 ≥ B-RP-L + 0.05 on final_mean | the VCEN claim is refuted if the difference upper bound is < 0.05 | — |
| P4.9 | V1 declared vs X3-online | ≥ X3 − 0.03 on final_mean and novel_comp | difference upper bound < −0.03 | — |

### 5.5 E-B5 — contextual conflict (B-R1: H3 kns-ridge-m2 router and X3 VFML online; no schema declared)

| id | level / rung | prediction | refutation | §29 |
|---|---|---|---|---|
| P5.1 | observable, V1 | final_mean ≥ 0.98 | upper bound < 0.98 | L3 |
| P5.2 | noisy, V1 (independent mode) | ≥ 0.92 (Bayes 0.957; B-RF 0.872; B-RP 0.861) | upper bound < 0.92 | L3 |
| P5.3 | missing, V1 (independent mode) | ≥ 0.53 (Bayes 0.573; B-RF 0.500; B-RP 0.480) | upper bound < 0.53 | L3 |
| P5.4 | history, V1/V2 schema-free | ≤ B-RP + 0.05 (**no gain without a declared history layout**); with a declared layout (if BENCH adds it, Q-SYNVCEN-1): ≥ 0.80 | schema-free lower bound > B-RP + 0.05 (would show that VCEN learns history routing schema-free, i.e. that my account is wrong) | — |
| P5.5 | indistinguishable, V1/V2 | Bayes − 0.05 ≤ final_mean ≤ Bayes + half-width (Bayes 0.229); leak pair: e_k + e_k′ interval contains 1 | mean above Bayes + half-width (leak) or below Bayes − 0.05 | control |
| P5.6 | noisy + missing, V1 vs H3 router | ≥ H3 router + 0.10 | difference upper bound < 0.10 | — |
| P5.7 | mode swap (stream mode on missing) | independent − stream ≥ 0.02 | difference upper bound < 0.02 (mode is then irrelevant) | diagnostic |

### 5.6 E-B6 — revision and recurrence (B-R1: X3 VFML online; no cue unless stated)

| id | preset / rung | prediction | refutation | §29 |
|---|---|---|---|---|
| P6.1 | calib, V1 stream mode | final_mean (current regime) ≥ 0.90 (B-RF 0.234; B-RP 0.730); savings ≥ 0.60 (B-RF 0.308; B-RP 0.033); final_on_same_regime_old_phases ≥ 0.90 (B-RP 0.723) | any upper bound below its threshold | L3 under F |
| P6.2 | calib, V1 | 3 ± 1 versions per slot in ≥ 4/5 seeds; median re-identification after a recurrence ≤ 3 events | < 3/5 seeds in band, or median > 5 events | L5 |
| P6.3 | calib, V1 | final_on_other_regimes ≤ 0.10. This is correct behaviour (revised cells, family F): with no cue, a single query cannot be both. A learner > 0.5 on current **and** other regimes would be a leak flag | lower bound > 0.10 | F |
| P6.4 | sparse, V1 | unchanged channels keep 1 version and score ≥ 0.95 at every evaluation point; final_mean ≥ 0.92 (B-RP 0.898) | unchanged-channel score upper bound < 0.95 at any point | L3 |
| P6.5 | long, V1 | savings ≥ 0.70; 3 ± 1 versions per slot | upper bound < 0.70 | L3, L5 |
| P6.6 | calib, V2 − V1 | final_mean difference ≤ 0.02 (NW1); V2 median re-identification ≤ V1's | lower bound > 0.02 | — |
| P6.7 | calib, V1 vs X3-online / B-DER | ≥ X3 − 0.05; ≥ B-DER + 0.10 on final_mean | difference upper bound below the margin | — |

### 5.7 E-B7 — feature expansion (B-R1: X1 AEN log-mode admission; initial map declared affine)

| id | mode / rung | prediction | refutation | §29 |
|---|---|---|---|---|
| P7.1 | zero, V1 (no expansion) | phase1_final_mean ≥ 0.85 **and** phase2_final_mean ≤ 0.70: shell data spawn input-region versions routable by the x-distribution cue model. **Versioning substitutes for representation by partitioning input space** | phase1 upper bound < 0.85, or phase2 lower bound > 0.70 | — |
| P7.2 | zero, V3 | phase1_final_mean ≥ 0.90; phase2_final_mean ≥ 0.80; shell_final ≥ 0.80 (B-RF −0.442 / 0.805 / 0.807; B-RP −0.852 / 0.715 / 0.715) | any upper bound below its threshold | L2, L3, L4 |
| P7.3 | overlap, V3 mode B (FullArchive backfill) | phase1_final_mean ≥ 0.80; phase2_final_mean ≥ 0.75 | either upper bound below | L2, L3 |
| P7.4 | overlap, V3 mode C (10% reservoir backfill, labelled approximate) | phase1_final_mean ≥ 0.70 | upper bound < 0.70 | L3 (approx) |
| P7.5 | zero, V4-on-V1 (protected residual, no admission) vs V3 | phase2 ≤ V3 − 0.05 (NW2) | difference lower bound > −0.05 | — |
| P7.6 | zero, V3 vs X1 AEN | ≥ X1 − 0.03 on phase1 and phase2 | difference upper bound < −0.03 | — |

### 5.8 E-B8 — long-horizon plasticity (B-R1: H1 tensor-product HDAM)

| id | preset / arm | prediction | refutation | §29 |
|---|---|---|---|---|
| P8.1 | h1000, V0+ declared tensor (D_rf′ = 128), unmatched memory (16.9 MB, reported) | final_mean ≥ 0.90 (B-RF 0.792; B-RP 0.870); acq_late ≥ acq_early − 0.03; acq_new_mech ≥ 0.60 (B-RF 0.482; B-RP 0.624); acq_novel ≥ 0.90 (B-RP 0.823); acq_minus_fresh ≥ +0.30 (positive transfer against a fresh VCEN on the same events) | any upper bound below its threshold (late-vs-early: difference upper bound < −0.03) | L3, D, L4 |
| P8.2 | h10000, same | final_mean ≥ B-RP − 0.04 (B-RP 0.920); acq_new_mech ≥ 0.50; acq_late ≥ acq_early − 0.05 | upper bound below the margin | D |
| P8.3 | V1/V2 declared, h1000 | ≤ 1 extra version per slot per 1,000 shifts; within ±0.01 of V0+ | > 2 extra versions with a loss > 0.01 | — |
| P8.4 | matched memory (E-B12 long preset, budgets ≤ 1 MB) | B-RP ≥ every VCEN rung (dense statistics are byte-inefficient: at 357 KB, D ≤ 298 in total) | VCEN − B-RP lower bound > 0 at any budget ≤ 1 MB | L5 (negative) |
| P8.5 | h1000 schema-free V3 | tensor family discovered (segment-constant e) in ≥ 4/5 seeds before shift 300; final_mean ≥ 0.85 | < 3/5 seeds, or upper bound < 0.85 | L4 |
| P8.6 | h1000, V6 − V5 (and V5 − V3) | \|Δ final_mean\| ≤ 0.01 and \|Δ acq_late\| ≤ 0.01 (NW3, NW4) | interval outside ±0.01 | — |
| P8.7 | h1000, V0+ declared vs H1-TPR | \|Δ\| ≤ 0.03 (same idea: structured features) | interval outside ±0.03 | — |

### 5.9 E-B9 — novel causal compositions (B-R1: X3 VFML / IMPL-W factored library, online, no window)

| id | preset / rung | prediction | refutation | §29 |
|---|---|---|---|---|
| P9.1 | calib (noisy codes), V1 declared (per-variable versions, ctx block as cue) | novel_zero_shot ≥ 0.55 (B-RF 0.263; B-RP 0.315); novel_dev_zero_shot ≥ 0.55; acquisition ≥ 0.85 (B-RF 0.810) | any upper bound below its threshold | L4 |
| P9.2 | calib, V1 | few_shot_cumulative ≥ 0.75 (B-RF 0.419; B-RP 0.634) **and** ≥ few_shot_fresh(B-RF) − 0.10: no negative transfer (fresh ridge 0.841) | either comparison refuted | L4 (G) |
| P9.3 | calib, V1 | 0.25 ≤ novelslot_zero_shot ≤ novel_zero_shot − 0.10 (no cross-variable transfer; stated limit) | novelslot ≥ novel − 0.03, or upper bound < 0.25 | stated limit |
| P9.4 | no_context, V1 | novel_zero_shot ≤ 0.40; few_shot_cumulative ≥ 0.65 | zero-shot lower bound > 0.40 (leak suspicion), or few-shot upper bound < 0.65 | L4 |
| P9.5 | calib, V1 vs X3-online | ≥ X3 − 0.05 on novel_zero_shot | difference upper bound < −0.05 | — |
| P9.6 | calib, V2 − V1 | ≤ +0.03 (NW1) | lower bound > +0.03 | — |

### 5.10 E-B10 — continual RL (B-R1: X3 VFML + CEM online; OA online world model; budgets matched)

| id | interface / level | prediction (V1 declared unless stated) | refutation | §29 |
|---|---|---|---|---|
| P10.1 | offline proxy | L1 ≥ 0.90 (B 0.859 / 0.893); L2 ≥ 0.55 (0.382 / 0.313; history-likelihood routing from one transition); L3 ≥ 0.90 (0.858 / 0.868); L4 ≥ 0.65 (0.582 / 0.598); L5 ≥ 0.60 (0.559 / 0.504) | any upper bound below its threshold | L3/L4, each level separately |
| P10.2 | offline L5, V2 − V1 | ≥ +0.03 (learned transitions for sparse recurring shifts: **the one family where V2 is predicted to pay**) | difference upper bound < 0.03 | — |
| P10.3 | interactive (matched interaction and CEM budgets) | normalised final mean: L1 ≥ 0.75 (ridgewm 0.704), L3 ≥ 0.72 (0.664), L5 ≥ 0.15 (0.050); unseen objectives: L1 ≥ 0.80 (0.786), L3 ≥ 0.78 (0.768) | upper bound below its threshold | L4 (zero-shot planning) |
| P10.4 | interactive L3, vs OA | ≥ OA + 0.10 | difference upper bound < 0.10 | — |

### 5.11 E-B11 — persistence (base E-B4; also revision preset)

| id | rung | prediction | refutation | §29 |
|---|---|---|---|---|
| P11.1 | V0+–V3, float mode | kill/restart outputs bitwise equal in 100% of cells (same thread count); persistent improvement (final − R_orig) > 0 with interval | any non-bitwise cell | L7 |
| P11.2 | V0+–V3, canonical mode | bitwise across thread counts 1 vs 2. Float mode is **not**: ≥ 1 differing output in ≥ 1 cell when threads differ (if float mode is also bitwise there, the canonical mode's cost is not justified at bench scale) | canonical mode non-bitwise in any cell | L7 |
| P11.3 | all | outputs identical with retrieval disabled (`uses_retrieval_at_inference = False`; the archive is never read at inference) | any difference | L7 |
| P11.4 | all | a 1-ulp perturbation of any sealed snapshot, registry family or closure config item is detected (refused / downgraded) in 100% of trials; probe-only detection would catch fewer (REPRO-1: 5–8 / 20) | any undetected perturbation | L1 |

### 5.12 E-B12 — fixed-memory Pareto frontier (strict accounting)

| id | preset / arm | prediction | refutation | §29 |
|---|---|---|---|---|
| P12.1 | E-B4 base, V1 declared | infeasible at 16 KB (no configuration with ≥ 1 version per trained pair fits; reported as excluded). At 262 KB, 1 MB and 4 MB: VCEN ≥ B-RP + 0.10 (B-RP 0.532 / 0.633 / 0.660). At 64 KB: VCEN ≥ B-RP − 0.05 | at any of the three larger budgets, difference upper bound < 0.10 | L5 |
| P12.2 | E-B4 base, schema-free | B-RP ≥ VCEN at every budget (**VCEN's most uncomfortable prediction**) | VCEN − B-RP lower bound > 0 at any budget | L5 (negative) |
| P12.3 | E-B4 base, V1 declared vs B-RP-L | at 262 KB and 1 MB: VCEN ≥ B-RP-L (paired) | upper bound of VCEN − B-RP-L < 0 at both | — |
| P12.4 | capacity preset (E-B2 base) | B-KNN ≥ max(B-RP, VCEN) + 0.15 at every budget ≥ 64 KB; \|B-RP − VCEN\| ≤ 0.05 | — (either refuted by its interval) | — |
| P12.5 | long preset (E-B8 base) | B-RP ≥ VCEN at ≤ 1 MB (= P8.4); at 4 MB VCEN ≥ B-RP − 0.03 | as stated | L5 |

### 5.13 "Not worth its complexity" predictions (the adversarial core)

| id | claim | where tested | what would rescue the rung |
|---|---|---|---|
| NW1 | V2 − V1 ≤ +0.03 everywhere except E-B10 L5 (P10.2) and E-B5 history with a declared layout | P4.5, P6.6, P9.6, P5.4 | ≥ +0.03 with interval on ≥ 2 families besides E-B10 L5 |
| NW2 | V4 (protected residual) is not better than V3 by > 0.02 on fresh / boundary / unseen splits, and V4-on-V1 is worse than V3 on new expressivity | P3.7, P7.5 | V4 − V3 lower bound > +0.02 on E-B3 fresh or E-B7 phase2 |
| NW2b | a replay-trained, unprotected residual committed transactionally (copy-on-write) matches V4 within 0.02 at matched bytes | E-B3, E-B7 (arm "V3+RR") | V4 beats V3+RR by > 0.02 |
| NW3 | V5 reduces persistent bytes by < 10% and changes scores by ≤ 0.01 on every bench family; its value is only as a repair for over-allocation and for never-recurring-regime streams, **which the bench does not contain** (Q-SYNVCEN-2) | all V5 runs | ≥ 25% byte reduction with ≤ 0.01 loss on any family |
| NW4 | V6 − V5 within ±0.01 (analytic core: plasticity loss is capacity/rank, not dormancy) | P8.6 | V6 − V5 lower bound > +0.01 on E-B8 acq_late |
| NW5 | V0+ − V0 is the largest single-rung gain on E-B1, E-B3, E-B8 (the substrate, not versioning) | P1.1, P3.1, P8.1 | another rung's gain larger on ≥ 2 of the 3 |
| NW6 | V1 − V0+ is the largest single-rung gain on E-B4, E-B5, E-B6, E-B9 | P4.4 etc. | V0+ − V0 or V2 − V1 larger on ≥ 2 of the 4 |
| NW7 | V3 − V2 matters only on E-B7 (declared) and on schema-free E-B3 / E-B8 (structure discovery) | P7.2, P3.4, P8.5 | V3 − V2 ≥ +0.03 on any other family |

### 5.14 What would falsify VCEN as a whole

- **F1 (no advantage on structured streams).** Consider VCEN's five favoured tests: P4.1 novel_comp, P6.1 final,
  P7.2 phase1 and phase2, P9.1 novel_zero_shot, and P10.1 L5. If the best VCEN rung is refuted on ≥ 3 of the 5, VCEN
  is not a better learner than replay on the streams it was designed for.
- **F2 (the gain is the prior, not the operator).** VCEN may win those tests while B-RP-L, given the same schema,
  matches it within 0.03 on ≥ 3 of the 5 (P4.8 and analogues). Then exact versioned evidence adds nothing beyond the
  declared factorisation, and a simpler design (trained encoder + replay + exact readout) should be preferred.
- **F3 (the six-step operator is unsafe).** V1 loses > 0.02 to V0+ on any compatible family (E-B1, E-B2, E-B3,
  E-B8), i.e. false-spawn control fails.
- **F4 (implementation leak).** Any VCEN arm above Bayes + half-width on E-B4 no_cue or E-B5 indistinguishable, or
  an RI leak-pair sum interval excluding 1.
- **F5 (integrity claim false).** Any undetected tamper of a sealed closure (P11.4), or a G1.3 snapshot changing
  output bits while its manifest verifies.

### 5.15 §29 levels targeted per rung

| rung | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---|---|---|---|---|---|---|
| V0 | — | yes (cumulative ridge, tol) | E-B1 ordinary only | — | constant state | — | yes (same threads) |
| V0+ | — | yes (+ canonical bitwise) | E-B1 incl. low-energy; E-B3/E-B8 partly | E-B3, E-B8 (declared) | constant state | — | yes (canonical: any threads) |
| V1 | sealed snapshots (G1.3, region = whole space) | per version | under F on E-B6; recurring E-B4 | E-B4, E-B9 novel compositions | versions track pairs/regimes | via Stage C | yes |
| V2 | protected-routing region (G2.2) | per version | marginal | marginal | — | — | yes |
| V3 | gated-residual region (G3.3) | exact backfill (Case 1 bitwise, Case 2 tol) | E-B7 | E-B7 expressivity; schema-free structure | **fails** with exact backfill (archive ∝ N); mode C only | — | yes |
| V4 | finite set only (G4.1) | — | not expected | — | — | — | yes |
| V5 | — | — | — | — | bytes (mode C), recoverability (mode B) | — | yes |
| V6 | — | — | not expected | — | — | — | — |

**Honest summary of the L3 outlook.** The §29 L3 thresholds are mean degradation ≤ 0.005 and worst ≤ 0.02
(normalised). VCEN is predicted to meet them only on E-B1, and possibly E-B8 with the declared tensor family. On E-B3,
E-B4 and E-B9 the predicted worst-task forgetting (≤ 0.08–0.10) misses 0.02. VCEN reduces forgetting relative to
both baselines there, but does not reach the milestone.

---------------------------------------------------------------------------------------------------------------------

## 6. Minimal implementation plan (for the Round-5 implementation team; authors do not evaluate)

### 6.1 Principle

Build V0+ → V1 → V2 → V3 on what already exists. Reuse:
- `clr.components` (RES-G): LinearEvidence NIG, ExactLSStats, FeatureRegistry, AdmissionTransaction, archives,
  solvers;
- `clr.protect` (RES-F): ClosureManifest, ProtectedComputation, CommittedState, TorchCommitGuard,
  TransactionalLearner;
- `clr.routing` (RES-F): NIGModule, Engine, the `bayes` / `comp` / `history` / `versioned` / `protected` routers,
  the harness, `leak.py`;
- `clr.mech` (RES-E, appeared after §5 was frozen): NIG with fresh tracker, GLR/BOCPD/CUSUM detectors and a
  six-step MechLearner. The Round-5 team should compare it against `assign.py` before building a second one;
- `clr.evalx` (runner, evaluator, sealed seeds);
- `clr.bench` (generators).

New code is limited to the assignment operator, the cue models, the inference modes, schema parsing and the learner
wrapper. V4–V6 are built only if their gates (§6.4) open.

### 6.2 Modules (new package `src/clr/vcen/`, owner: the Round-5 implementation team)

| order | module | content | reuses | tests (`tests/test_vcen.py`) |
|---|---|---|---|---|
| 1 | `schema.py` | parse `x_layout` strings of E-B3/E-B4/E-B8/E-B9/E-B10 into typed column blocks; schema-free default | — | every bench layout parses; block sizes sum to in_dim |
| 2 | `substrate.py` | R_0 builder (affine, RF, **product family** φ ⊗ [e, 1] as a new `FeatureFamily` kind with dependencies, per-slot block families); NIG log marginal from (S, B, syy, n); per-family type-II-ML λ (grid, coordinate ascent) | `components.registry`, `components.evidence` | log marginal = brute-force Gaussian marginal on small data (≤ 1e-10); selected λ order-invariant in canonical mode (bitwise); E-B1-like synthetic: low-energy direction recovered |
| 3 | `library.py` | `Version` (LinearEvidence + cue NIW + snapshots + status), `SlotLibrary`, `state_dict` / `load_state_dict`, `integrity_manifest` | `components.evidence`, `protect.guard` | per-version W = `solvers.reference_ridge` on its evidence (≤ 1e-10); canonical mode bitwise under permutation; snapshot closure verifies and refuses after a 1-ulp tamper; restart bitwise |
| 4 | `assign.py` | the six-step operator (§1.3): robust Student-t predictive, reliability and drift alternatives, BOCPD (R_max = 256), fixed-lag commit, routability (R-a, R-b), spawn / reuse / absorb / flag | `routing.modules` (NIG predictive) | synthetic streams (the same generators as `checks/`): stationary → 0 spawns in 10⁴ samples; ABAB → 2 versions + reuse ≤ 3 events; noise jump ×3 → 0 spawns with the reliability alternative; capacity saturation → no spawns; drift → no version chain with the drift alternative; TV = 0 pair → posterior = prior |
| 5 | `route.py` | V1 generative posterior (cue, declared history, stream / independent modes, top-k exact zeros); V2: Dirichlet transitions + hazard, ridge router with exact LOO selection, merges, window re-split, ambiguous flag, protected-routing mode (refinement + margin certificate) | `routing.routers.Engine` where compatible | mixed vs single batch: bitwise in canonical mode, ≤ 1e-15 in float mode; leak pair e_k + e_k′ ≈ 1; refinement region bitwise after 100 new versions |
| 6 | `expand.py` | V3 candidates (AGOP subsets, segment-constant tensor, certified-zero bumps, frozen trained encoders), version-tagged archive, copy-on-write successors | `components.admission`, `components.registry` archives | Case 1 bitwise vs from-scratch; Case 2 ≤ 1e-10; gated-residual region bitwise on the certified box (Lemma Z); tombstones refuse re-admission |
| 7 | `learner.py` | `VCENLearner` (PROTOCOL §1 + `observe_event`, `predict_uncertainty`, `integrity_manifest`, `diagnostics` with versions per slot, assignments, routing posteriors, spawn log and bytes by component, `uses_retrieval_at_inference = False`); `build(public_spec, rung, layout=None, mode=..., **cfg)` | `evalx.learners` pattern | evalx negative controls pass (`tests/test_evalx.py` style): frozen, shuffled, tamper, leak |
| 8 | `planner.py` | VCEN per-variable library as a `clr.planning` world model (posterior mean / Thompson) | `clr.planning` CEM | same budget accounting as ridgewm |
| gated | `residual.py` (V4), `consolidate.py` (V5), `renew.py` (V6) | as §1.4 | `protect.constrained`, `protect.bank` | as RES-F's test_protect, plus closure coverage |

### 6.3 Experiments (manifests in `experiments/VCEN-R5-<family>/`, registered before running)

1. **Smoke (dev seed 0):** V0+, V1 on E-B1, E-B4, E-B6 (≤ 10 CPU-min).
2. **Development (dev seeds 0–2; tuning seed 100, ≤ 4 configurations per learner):** every family × {V0, V0+, V1,
   V2, V3} × {declared, schema-free}, plus baselines B-RF, B-RP, B-DER, B-RP-L, B-KNN. Calibration cells are reused
   where the configuration is identical.
3. **Gate decisions (§6.4)** on development results only.
4. **Confirmatory (5 sealed seeds)**, judged by §5.0's rules by EVAL, not by the implementers. The ORACLE routing arm
   is run on E-B4, E-B5, E-B6 and E-B9 and labelled diagnostic.

### 6.4 Gates (pre-registered, so that complexity is earned)

- **G-V2:** V2 enters the confirmatory set only for families where development shows V2 − V1 ≥ +0.03. Otherwise V2
  is reported as development-only.
- **G-V4:** V4 is built only if V3 leaves a measured fresh-sample residual gap on E-B3 or E-B7 that a replay-trained,
  transactionally committed residual (V3+RR) cannot close within 0.02. Otherwise NW2 is accepted without building V4
  beyond a minimal prototype.
- **G-V5:** built only if any development run shows ≥ 2 duplicate versions per slot (ARI-based), or if Q-SYNVCEN-2's
  never-recurring-regime stream exists.
- **G-V6:** built only if V4 is built and its residual shows dormant-unit fraction > 0.3 or acq_late < acq_early −
  0.05.

### 6.5 Compute budget (1 BLAS thread; estimates [HYP])

| block | cells | per cell | total |
|---|---|---|---|
| E-B1/2/3/7 dev, 5 rungs × 2 arms × 3 seeds | ≈ 120 | ≤ 1 min | ≈ 2 CPU-h |
| E-B4/5/6/9 dev | ≈ 150 | 1–2 min | ≈ 4 CPU-h |
| E-B8 h1000 (tensor) / h10000 | 30 / 6 | 5 / 30 min | ≈ 5.5 CPU-h |
| E-B10 offline + interactive (3 levels) | ≈ 40 | 2–5 min | ≈ 2.5 CPU-h |
| E-B11 (canonical mode, E-B4 base) | 10 | ≈ 10 min | ≈ 1.7 CPU-h |
| E-B12 (5 budgets × 3 presets × arms) | ≈ 90 | 1–5 min | ≈ 4 CPU-h |
| baselines not already calibrated (B-DER, B-RP-L, B-KNN) | ≈ 150 | 1–3 min | ≈ 4 CPU-h |
| **development total** | | | **≈ 24 CPU-h** (2 CPUs → ≈ 12 h wall) |
| confirmatory (5 sealed seeds, gated rungs only) | | | ≈ 25–35 CPU-h |

---------------------------------------------------------------------------------------------------------------------

## 7. CAM integration path (DIRECTIVE Part 5 §30, Part 6)

The research copy only (`cam_rehab/common/camlive_c8db8c48a/`, REHAB-A's `camrehab` package and REHAB-B's `rehab_b`).
No live CAM code, run, checkpoint or authority setting is touched. Learned-policy authority is never forced.

| stage (§30) / Part 6 item | VCEN component | integration point (verified by REHAB-A, `cam_rehab/A/SYMBOLS.md` [CODE @c8db8c48a]) | precondition from the bench |
|---|---|---|---|
| B: cumulative analytic head (item 1) | V0+ on a **frozen, content-hashed** CAM feature map: the φ of `FastBeliefState` (`nn/fast.py:704`), registered as a `FeatureFamily`. A trunk change registers a *new* family and new versions; statistics are never accumulated over a drifting basis | `model.new_fast_state()` (`nn/model.py:312`); REHAB-B `rehab_b/analytic_head.py` | P1.1–P1.2, P11.1–P11.4 |
| D: learning operator (items 2, 3) | every VCEN write is an evidence transaction (observe → propose → validate → commit/rollback) through REHAB-B's unified operator (`rehab_b/operator.py`). Evidence = **matured, verified outcomes only**, weighted by verification reliability. AUDIT-1's near-zero-information per-decision LCL steps (81% of core step length in run 22) never become evidence | `ContinualLearner._frequent_update` (`credit/learner.py:1408`) is *not* used for VCEN state; `LossProvider` (`learning_api.py:122`) not needed (no gradients) | P6.1 (revision without destroying recurring regimes) |
| C: versioned mechanism heads (item 10) | V1 per-outcome-variable version library. It replaces FastBeliefState's CUSUM-reset-with-forgetting (`change_h = 12`, `change_forget = 0.1`) with latent-cause re-activation of old versions. Student-t predictive uncertainty is passed to candidate scoring | `model.register_head` (`nn/model.py:320`) via a thin non-torch wrapper, or REHAB-A's agent hook; camrehab controlled worlds (`clr.worlds`) | P6.x, P9.x, P10.x |
| E: cross-run retention (item 4) | sealed snapshots + closure manifests + out-of-band lineage ledger = historical-best baselines across warm starts. The promotion gate compares against lineage-best (REHAB-B `rehab_b/lineage.py`), not against the previous checkpoint | `PromotionGates` (`credit/checkpoint.py:783`), `AnchorSet` (`credit/retention.py:59`) | P11.4 |
| F: decision usefulness (items 6, 7) | REHAB-A's conditions, plus: VCEN disabled, VCEN enabled, VCEN reset to initial state, retrieval disabled. VCEN predictions influence actions only through CAM's existing authority / betting gate | REHAB-A `camrehab.agents`, sealed evaluator | P10.3 (planning with the library beats ridgewm at matched budget) |
| persistence (item 8) | `clr.verify.save_state` of the registry, versions, snapshots and ledger; fresh-process evaluation, bitwise | `credit/checkpoint.py` (`CheckpointManager` :853) | P11.1 |
| plasticity (item 5) | functional measurements only: acquisition of new outcome regimes, recurrence latency, savings. Weight norms and rank are not used as evidence | REHAB-A A2–A4 measurement suite | P6.1, P8.1 |

**Order.** Stage B only after P1.1/P1.2/P11.x hold on sealed seeds. Stage C only after P6.1 and P9.1 hold. Stage F
last.

**Known risk** [EMP-ours, REHAB-B PROGRESS]: in the research copy the outcome was not linearly decodable from F = 16
CAM features (oracle ridge R² ≈ 0), and only R² 0.46 at F = 32. A VCEN head inherits the representation's ceiling.
V3's admitted families, computed from CAM's own observation schema, are the route to more, and are evaluated under
Stage F, not assumed.

---------------------------------------------------------------------------------------------------------------------

## 8. Adversarial self-assessment

### 8.1 Strongest predictions (most likely to hold, most informative if they fail)

- **P7.2 / P7.1 (E-B7).** Certified-zero admission makes retention of the old function and new expressivity compatible
  *because* the new relationship lives on a new region (G3.3/G3.4). V1 alone turns representational inadequacy into
  input-space partitioning.
- **P6.1 (E-B6).** Versioned exact evidence with history-based re-activation beats cumulative ridge and replay on
  current-regime accuracy *and* recurrence savings. Replay's savings are 0.033.
- **P1.1 (E-B1).** Evidence-optimal per-family priors recover late low-energy directions. This is also a warning: the
  "ridge loses them" finding is a prior-choice artefact, not a limit of exact evidence.
- **P5.5 / P4.7 (controls).** VCEN does not beat Bayes on indistinguishable regimes. If it does, the implementation
  leaks.

### 8.2 Weakest predictions (most likely to fail, and what failure would mean)

- **P12.1 / P12.3 (E-B12 with a declared schema).** Per-version dense statistics make VCEN byte-hungry. If B-RP-L
  beats VCEN at 262 KB, the exact-evidence substrate is not worth its bytes at bench scale.
- **P3.4 / P8.5 (schema-free structure discovery).** Detecting segment-constant columns and admitting a tensor family
  is plausible but untested. If it fails, VCEN's compositional gains depend entirely on a declared schema (F2).
- **P4.3 (version count tracks (slot, mechanism) pairs).** X3's history (17 correct + 1 duplicate + 1 absorbed) says
  allocation errors are common. ARI, not counts, decides.
- **P10.1 L2 / L5 (E-B10).** Single-transition history routing in confounded, delayed worlds may be far weaker than
  stated. C-R2CAUSAL-8: online identification loses 0.04–0.25 of return.
- **P2.2 (no spurious spawns at capacity saturation).** This rests entirely on the NIG noise estimate absorbing
  unexplained variance. `checks/` probes it on synthetic data.

### 8.3 The question VCEN cannot answer

The central question of DIRECTIVE §36 is: can we learn *new nonlinear abstractions* without invalidating old ones?
VCEN answers by never changing old abstractions. New ones are admitted as immutable families (V3), old versions are
kept, and the shared nonlinear part learns only by admission or by protected residuals. This *avoids* representation
drift rather than solving it:
- V3's frozen trained encoders are a one-shot representation-learning step per admission, not continual
  representation learning;
- V4's protected residual is the only continually trained nonlinear component, and its guarantee is finite-set only
  (G4.1).

If the evidence (NW2 refuted) shows that a continually trained shared representation with replay generalises better
at matched bytes, VCEN's "freeze and version" answer is the wrong one for representation learning. VCEN would then
reduce to its strongest parts: versioned exact readouts (V1) over representations learned elsewhere. That is SYN-SIMPLE's
territory, and this design says so in advance.


---------------------------------------------------------------------------------------------------------------------

## 9. Post-registration feasibility checks and design amendments

Checks were run after §5 was frozen (2026-12-08T23:03:22Z, `PREDICTIONS_FROZEN.md`, sha256 in `PROGRESS.md`). They use
only this team's synthetic generators, not `clr.bench` families. CPU 52, 1 thread, ≈ 1.5 CPU-min in total. Scripts,
stdout and JSON are in `checks/`. Every number is [EMP-ours], single team, 3 seeds, a simplified operator (batch-level
decisions, τ = 10, persistence m_p = 2, 64 RFF + affine features, batch 16): it is a premise test, not the Round-5
implementation.

**Streams.** Each stream is 4,800–9,600 samples, x ∈ R⁴, tanh-network mechanisms, noise 0.05 unless stated:
- stationary;
- Student-t(3) noise;
- an A/B/A/B/A alternation with 960-sample phases;
- a noise-scale jump ×3 on an unchanged mechanism;
- a linear drift A→B over 2,400 samples;
- 2,000 random facts (D = 69 features, so far beyond capacity) in blocks of 100 × 2 repeats.

**Arms.**
- **noalt** (X3-like): Student-t with 2a_n degrees of freedom, fixed noise prior for "new", hypotheses {reuse, new}
  only.
- **full** (check 1): robust Student-t (ν ≤ 4), empirical-Bayes noise prior, reliability (×2, ×4) and drift
  (discounted shadow, γ = 0.98) alternatives, and a per-batch prior-predictive "new".
- **full_bocpd** (check 1b): as full, but "new" is the log-mean-exp over candidate versions started at each of the
  last 8 batch boundaries, each accumulating from its start.
- **bocpd_nodrift**: full_bocpd without the drift alternative.

| stream | noalt: versions (3 seeds) | full (check 1) | full_bocpd | bocpd_nodrift | truth |
|---|---|---|---|---|---|
| stationary | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 | 1 |
| Student-t(3) noise | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 | 1 |
| noise jump ×3 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 | 1 |
| random facts beyond capacity | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 | 1 (spawns would be harmful) |
| A/B/A/B/A | 2, 2, 2 (re-identification 1 batch) | **2, 1, 1**: the drift alternative absorbed the switch in 2/3 seeds (54 and 70 drift batches; B's evidence went into A's version) | 2, 2, 2 (first switch 1–3 batches, recurrences 1 batch; 38–57 drift-labelled batches) | 3, 2, 2 (one duplicate) | 2 |
| drift A→B | 1, 1, 2 | 1, 1, 1 | 2, 1, 2 | 2, 2, 3 | (1 drifting mechanism; ≤ 2 acceptable) |

**Findings** [EMP-ours]:
1. The premise behind P2.2 holds in this simplified setting: a capacity-saturated NIG version absorbs unexplained
   variance into its noise posterior and does not spawn (0/3 seeds in every arm).
2. Check 1 **found a design flaw**. A drift alternative that accumulates (discounted shadow) set against a "new"
   hypothesis that does not (per-batch prior predictive) swallows genuine switches and contaminates versions. With
   the BOCPD-style "new" that §1.3 step 2 specifies, switches are found again (3/3), but the drift hypothesis still
   labels 38–57 batches as drift and routes their evidence into the current version.
3. The X3-like noalt rule was as good as or better than every elaborate arm on all six streams. The reliability
   alternative was never decisive: it won 0–8 batches. In this operator, unlike in X3 (C-R2CAUSAL-7), the noise jump
   produced **no** duplicate in any arm. The probable reason is that the NIG noise posterior adapts and τ = 10 with
   m_p = 2 is conservative. This is not confirmed.

**Amendments for Round 5** (implementation spec only; §5 predictions unchanged):
- **A1.** "new" = BOCPD run-length mixture (mandatory; check 1 shows the failure without it).
- **A2.** The drift alternative is removed from V1–V5 assignment. Drift is tracked only by V6's scratch version with
  forgetting, which never writes into an exact version. Drift episodes in V1 are accepted as chains of ≤ 3 versions
  and reported.
- **A3.** The reliability alternative is an ablation arm (V1-rel), not a default, until a stream shows it is needed.
  The R2-CAUSAL noise-jump failure should be re-tested with X3's own operator next to VCEN's on E-B6-style streams.

**Consequence for the adversarial verdict.** On these streams the six-step operator's extra hypotheses added
complexity without benefit and introduced one failure. This is further evidence for the §0 verdict pattern:
*the simplest version of each mechanism that survives the controls should be the default.*

**Re-check of R2-GEN** (reviews finalised 22:58–23:06 UTC, re-read before finalising). The X1 review adds three
points:
- AEN-1 *as a system* is not order-invariant. This is consistent with G1.1: VCEN's partitions are order-dependent.
- AEN-0 local tiles fail on the lab's standard compositional stream (−0.04…0.41 vs 0.786 analytic). This supports
  VCEN's choice of global RF / tensor / per-slot families over tiles.
- Compositional power needs a decomposition search (Q-R2GEN-1). VCEN's V3 covers only the segment-constant-descriptor
  special case (P3.4, P8.5); general decomposition discovery remains open.

The H2 review, final, keeps the protected-computation discipline and drops the slot substrate. VCEN adopts exactly
that split (§1.2, V4). No §5 prediction depended on unfinalised R2-GEN numbers.

## 10. Requests and open questions raised by this design (also in KB_ENTRIES.md)

- **Q-SYNVCEN-1 (BENCH).** Declare `x_layout` for E-B5 (`[x(d), kappa(...)]` / `[x(d), hist(H × (d + k))]`) and E-B6
  cued, as E-B3/4/8/9/10 do. Without it, history-level routing can only be learned from raw columns (P5.4).
- **Q-SYNVCEN-2 (BENCH).** Add a stream with never-recurring regimes (≥ 1,000 shifts) and one with recurring regimes
  plus slow drift. These are the only settings where V5 consolidation and V6 renewable capacity could earn their
  complexity (NW3, NW4), and the bench has neither.
- **Q-SYNVCEN-3 (EVAL).** Add B-RP-L (replay MLP given the same declared schema) to the baseline set. Without it a
  structured design's gains cannot be attributed to its learning operator rather than to its prior (F2).
- **Q-SYNVCEN-4 (THEORY).** Give a frequentist false-spawn bound for the BOCPD-new / Student-t operator under
  misspecified noise (THEORY-R2 C1 covers only the Bayesian case). Check 1b's 0/18 false spawns is not a bound.
