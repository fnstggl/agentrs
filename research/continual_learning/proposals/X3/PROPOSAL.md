# ARCH-X3 — Accumulate mechanisms, not tasks: a Versioned Factored Mechanism Library (VFML) for CAM

Team ARCH-X3 (independent architecture discovery, Round 1). Written 2026-12-08 without reading `lit/`, `theory/`,
`audit/`, other proposals or `kb/claims.md` (independence rule). Every claim carries an evidence tag
(README rule 5). Prototype: `proposals/X3/proto/` (numpy/torch, CPU). Results: Section 6. Proofs: Appendix A.
Literature: Appendix C (25 references, each checked against the publisher's or arXiv page during this round).

---------------------------------------------------------------------------------------------------------------

## 0. Thesis in one paragraph

An acting agent should store the **parts of the world that are invariant across its objectives and that change
sparsely**: the causal mechanisms `s'_j = f_j(pa_j, a, ε)`. It should not store policies or values, which mix every
mechanism with one objective. Under a mechanism shift, the right response is to **add a version** of the one
mechanism that changed, not to overwrite it: when the world can change back, revising and versioning are different
inferences. VFML is a library of mechanism versions. Each version is an exact conjugate-Bayesian (NIG) linear model
over immutable random features of a candidate parent set. Learning inside a version is addition of sufficient
statistics. A per-variable latent-cause inference, using exact closed-form Bayes factors, decides whether each new
transition revises the active version, re-activates an old one, or founds a new one. Novel objectives are handled by
planning through the composed model, with zero additional learning. Unseen combinations of known mechanism versions
are handled by recombination. Under stated assumptions the library grows with the number of distinct mechanism
versions, `Σ_j M_j`, rather than with the number of tasks or joint contexts (up to `∏_j M_j`). Retention is exact
conditional on correct identification. Identification error falls exponentially in the evidence an identification
window carries. On the toy world built here the prototype shows the predicted separation from task-level mixtures,
perfect-memory ridge, forgetting ridge and an MLP with replay, and it shows the predicted failures (Section 6).

---------------------------------------------------------------------------------------------------------------

## 1. Answers to the eight questions of Part 2 §2

**Q1. What fundamentally causes catastrophic forgetting?** Three distinct causes, which are usually conflated:
(i) *Interference*: shared parameters are moved by a loss that no longer contains the old data. This is the
optimisation view; GEM, EWC and OGD all act on it. (ii) *Mis-attributed non-stationarity*: when the world or the task
changes, a learner with no latent context has to explain contradictory data with one function. Its implicit
stationarity assumption then makes overwriting (with forgetting) or averaging (with perfect memory) the
*statistically correct* response; see the averaging lemma T7 [THM-ours]. No optimiser fixes this; it is a modelling
error. (iii) *Wrong unit of knowledge*: a policy or value function is a function of **all** mechanisms **and** the
objective. A sparse change of either invalidates it densely (T8 [THM-ours]), so knowledge stored this way must be
relearned even when 95% of the world is unchanged. For an agent, (ii) and (iii) dominate. They are architectural,
which is why this proposal is architectural.

**Q2. Can knowledge be represented so that learning is inherently additive?** Yes, in two nested senses. *Within* a
mechanism version: exponential-family conditionals over fixed features have sufficient statistics that form a
commutative monoid under `+`. Updates are therefore order-independent and batching-independent, and they are exactly
equal to batch training (T1 [THM-ours], verified numerically: Section 6.4). *Across* regimes: the library is an
append-only disjoint union of versions. A new regime adds an element and never edits another. Additivity breaks in
exactly three places: (a) a feature map changes (statistics are no longer comparable); (b) a transition is assigned to
the wrong version (contamination); (c) two versions are merged wrongly. VFML makes (a) impossible by construction:
feature maps are immutable, seeded and stored. It controls (b) with fixed-lag commits, change-point splitting and a
time-uniform test (T4), and (c) with exact merge Bayes factors plus an archive that makes merges reversible.

**Q3. Can nonlinear computations be updated with exact functional preservation?** Not in general for shared nonlinear
parameters moved by gradients: null-space constraints preserve outputs only to first order, and only on the sampled
inputs. Exact preservation is easy when the system is *nonlinear in its inputs but linear in its learnable
parameters, with learnable blocks structurally isolated*. Each VFML version is a random-feature network whose hidden
layer is frozen and whose output layer is an analytic posterior. Untouched versions are preserved bit-for-bit
(T2 [THM-ours]; fresh-process check in Section 6.4). The price is expressivity: Section 4 F12 and the roadmap.

**Q4. Can an intelligence accumulate knowledge without proportional parameter growth?** It cannot avoid storing what
is genuinely new. A counting argument (Lemma T5b [THM-ours]) shows that any learner which must re-predict `Σ_j M_j`
adversarially chosen mechanism versions to accuracy ε needs `Ω(Σ_j M_j log P_ε)` bits, where `P_ε` is a packing
number of the mechanism class. What it can avoid is growth with **tasks**: objectives are unbounded in number, and
joint contexts grow as `∏_j M_j`. VFML's growth is `Σ_j M_j` plus a controlled spurious term (T5). This is
order-optimal in the number of modules. The open question is how many distinct mechanisms a world contains: under
continuous drift or hidden state, that count is unbounded (Section 4 F1 and F2, Section 6.3).

**Q5. Can new capabilities emerge through composition rather than memorisation?** Yes, and for an agent this is the
main source of transfer. *Unseen objectives* need no learning at all: the model is objective-independent, and
planning error is bounded for every reward simultaneously (T6 [THM-src + THM-ours]). *Unseen worlds* that recombine
known mechanism versions are identified per variable and predicted by recombination (T3; Section 6.1 "unseen-combo"
column). A task-level mixture cannot do the second, by construction.

**Q6. Can representations evolve without invalidating knowledge?** Only with versioning. In VFML the
"representation" is (variables, feature maps, parent sets). A new feature block or parent set is a **new hypothesis
with its own statistics**. It starts empty unless raw transitions are archived; with an archive, backfill is exact.
It competes with existing hypotheses by prequential evidence on common data and replaces nothing until it wins on
held-out evidence. The old one is retired only after independent validation, and remains in the archive
(directive §11). Changing the *variables themselves* (causal representation learning from raw sensors) is the
genuinely unsolved part (Section 4 F13).

**Q7. What would an architecture designed from scratch for indefinite learning look like?** In outline: (1) an
append-only evidence log; (2) a library of small, immutable-feature, analytically updated mechanism modules, keyed
by (target variable, version, parent set); (3) online latent-cause inference that routes evidence to modules using
calibrated, time-uniform tests; (4) a planner that composes modules for whatever objective arrives; (5) slow
consolidation that merges, re-learns structure and migrates features, always reversibly; (6) explicit growth and
cost accounting. Every derived object (policies, successor features, value caches) is a *materialised view* that is
recomputed when a mechanism it depends on changes. It is never the source of truth.

**Q8. Mathematical structures from outside mainstream continual learning.**
(a) *Sequential testing, e-values and Ville's inequality* [THM-src Howard et al. 2021]: these give time-uniform
control of spurious module allocation (T4), which ad-hoc novelty thresholds lack. (b) *Commutative monoids and CRDTs*
[PR Shapiro et al. 2011]: sufficient statistics are a state-based CRDT, so learning state from many CAM instances or
shards merges exactly and in any order. (c) *Version control and persistent data structures*: immutable versions,
provenance, reversible merges. (d) *Latent-cause models of animal learning* [PR Gershman, Blei & Niv 2010]: extinction
creates a new latent cause and does not erase the old association. VFML's "switch back to an archived version" is the
engineering analogue of renewal; this is an analogy, not evidence. (e) *Bayesian non-parametrics* (CRP and DP
mixtures) for evidence-driven growth. (f) *Decomposability of DBN structure scoring* [PR Friedman, Murphy & Russell
1998]: with no intra-slice edges, each variable's parent set can be scored independently, with no acyclicity search,
so exact Bayesian structure averaging per variable is cheap.

### Challenge to the directive's suggested hybrid (Architecture D: growing neural features + global analytic heads)

I agree that the learning operator should be analytic sufficient statistics. I disagree on three points.
**(1) The target "equivalence to joint training on all history" is wrong when the world changes.** Joint ridge on
contradictory regimes converges to their data-weighted average and is wrong for every regime (T7). In the prototype,
exact perfect-memory ridge on the same features (JointRidge) has the worst current-context error of all learners:
NMSE 0.33, against 0.08 for VFML (Section 6.1) [EMP-ours]. The right target is *context-conditional* joint training:
exact joint training **within each latent cause**. **(2) A single
global head over a growing feature vector** entangles every mechanism in one `O(D²)` covariance and gives no
locality: a change in one mechanism is a change of the global head. **(3) The unit of growth should be "mechanism
version", not "feature block per task"**, or growth tracks tasks. The hybrid is recoverable as a special case of VFML:
one analytic head per (variable, version, parent set).

**On successor features (SF) and generalised policy improvement (GPI)** [PR Barreto et al. 2017]: they give zero-shot
transfer across *linear rewards on fixed features*. But ψ^π depends on the whole transition kernel and on π, so one
mechanism shift changes ψ for every feature downstream of it (T8). SFs are an excellent *cache* for repeated planning,
and VFML can derive them from its mechanisms; they are a poor canonical store.

---------------------------------------------------------------------------------------------------------------

## 2. The proposal: Versioned Factored Mechanism Library (VFML)

### 2.1 Setting and assumptions (what the guarantees need)

The agent observes a factored state `s_t ∈ R^J` (variables or objects; for CAM, typed state fields), takes actions
`a_t ∈ R^{d_a}`, and receives objectives as reward functions or goal predicates at decision time.
- **A1 (factored Markov transitions).** `s'_j ⟂ s'_{-j} | (s, a)` and `s'_j ~ p_{j,c_j}(· | s_{pa(j,c_j)}, a)`.
- **A2 (latent piecewise-stationary mechanism versions).** Each variable has a latent version `c_j(t) ∈ {1..M_j}`.
  Versions switch at unknown times and recur; the switching of different variables can be arbitrary.
- **A3 (sparse shift)** [PR Schölkopf et al. 2021, the "Sparse Mechanism Shift" hypothesis]. Typically only a few
  `c_j` change at a time. This is *not* needed for correctness, only for the efficiency argument.
- **A4 (bounded in-degree).** `|pa(j,c)| ≤ k` (k = 2 in the prototype), with the action always a candidate input.
- **A5 (well-specified versions)** for the *exact* parts of T3, T4 and T5: each version's conditional lies in the model
  class (NIG-linear on the fixed features). The prototype deliberately violates A5 (true mechanisms are tanh
  networks); Section 6 reports what that costs.
- **A6 (distinguishability).** Distinct versions differ on the visited input distribution (Bhattacharyya distance
  `D_B > 0`). Versions that never differ where the agent acts are, for that agent, the same mechanism (F5).

### 2.2 Persistent state (everything that survives a restart)

```
FeatureBank          immutable: for every candidate parent set P (|P|<=k) the seeded map
                      phi_P(s_P,a) = [1, z, sqrt2·cos(Ω_P z + b_P)],  z = (s_P, a)     (Ω_P, b_P stored + seed)
Library[j]           for every target variable j (more generally a "group" of variables):
   version v:        for every candidate parent set P:  G = Σ φφᵀ (F×F), h = Σ φ y (F), yy = Σ y², n
                     + provenance (ids of committed transitions), birth time, true-label counts (eval only)
Archive              statistics of every merged-away version + merge log (reversible)
EvidenceLog (opt.)   append-only raw transitions (enables exact backfill / re-assignment)
Hyper-parameters     α (weight prior precision), (a0,b0) noise prior, parent-set prior π(P), τ_new, τ_switch, τ_merge, W
```

Everything in the library is a sufficient statistic, so `save` is a dump of arrays plus a JSON manifest.
`load` regenerates the feature bank from its seed and **asserts bit-equality** with the stored `Ω_P, b_P`
(`fml.py:MechLibrary.load`).

### 2.3 Forward computation

For version `v` of variable `j`, parent set `P`, conjugate Normal-Inverse-Gamma posterior (prior `w|σ² ~ N(0, σ²/α I)`,
`σ² ~ IG(a0,b0)`): `Λ = αI + G`, `m = Λ⁻¹h`, `a_n = a0 + n/2`, `b_n = b0 + (yy − hᵀm)/2`.
The predictive for input `x` is Student-t with mean `φ_P(x)ᵀm` and scale² `(b_n/a_n)(1 + φᵀΛ⁻¹φ)`.
The log evidence is `log p(D|P) = −(n/2)log2π + (F/2)logα − ½log|Λ| + a0 log b0 − a_n log b_n + logΓ(a_n) − logΓ(a0)`.
- **Prediction** of `s'_j` under version `v`: Bayesian model average over parent sets with weights
  `w_P ∝ π(P) p(D_v | P)`.
- **Identification** of the active version from a window `D_w`: `log p(D_w | D_v) = log p(D_v ∪ D_w) − log p(D_v)`,
  computed exactly from summed statistics, per variable. The joint context is the product of the per-variable MAP
  versions, so a never-seen combination is identified as easily as a seen one.
- **Acting**: model-predictive control (CEM) through the composed per-variable means, for whatever reward or goal is
  given. No objective-specific parameters exist.

### 2.4 Learning rules (online, task-agnostic, no task labels)

For every variable `j` (in parallel; each variable has its own active version `c_j` and pending window):
1. **Pend.** The new transition enters a pending window. Transitions are committed to `c_j` only after a lag of
   `W` = 20 steps, in batches of 10 (fixed-lag smoothing). This prevents contamination during the detection delay.
2. **Gate (cheap).** If the newest residual has squared standardised error `> 9` under `c_j`'s predictive (or
   every 12 steps regardless), run the exact test.
3. **Detect (exact, cheap).** Compute `E_v = log p(window | D_v)` for `c_j` and for the top-3 other versions, ranked
   by plug-in score on the 8 most recent transitions. Also compute `E_new = log p(window | prior)`. A change is
   *detected* if `E_new − E_{c_j} > τ_new` (10 nats) or `E_v − E_{c_j} > τ_switch` (5 nats). `E_new − E_{c_j}` is
   exactly the log of the martingale used in T4.
4. **Decide (change-point aware; rule v2).** For every candidate `h` (each known version ≠ `c_j`, and "new"), compute
   `S_h = max_τ [log p(window[:τ] | D_{c_j}) + log p(window[τ:] | D_h)]`, maximising over every τ. Then:
   - *spawn* "new" at its τ if `S_new` beats both staying and every switch by `τ_new`;
   - else *switch* to the best known `h` at its τ if `S_h` beats staying by `τ_switch`;
   - else keep `c_j`.
   The prefix goes to `c_j` and the suffix to the chosen version, both exactly. A predictive that is uncertain in an
   unexplored region absorbs data (revision); only a *confident contradiction that no known version explains* creates
   a version. This is the operational line between "revise", "re-identify" and "version".
   (Rule v1, used in the first runs, compared whole-window hypotheses only. It spawned duplicates after genuine
   switches back to known versions; Section 6.3.)
5. **Merge (slow).** Every 150 steps, for versions touched since the last round, merge `v,v'` if
   `log p(D_v ∪ D_{v'}) − log p(D_v) − log p(D_{v'}) > τ_merge` (= 0, the Bayes decision). This is exact from
   summed statistics. The absorbed statistics go to the archive, so the merge is reversible.
6. **Structure.** The parent-set posterior inside each version is exact BMA over all `|P| ≤ 2` sets (21 sets for
   J = 6). It is decomposable per variable because there are no intra-slice edges.

The variants used as ablations come from the same code (`fml.py` docstring): **TML** (one latent cause for the whole
dynamics, i.e. a task-level CRP-style mixture with transfer-initialised new contexts, in the spirit of MOLe
[PR Nagabandi et al. 2019] and infinite GP mixtures [PR Xu et al. 2020]); **JointRidge** (a single version; exact
perfect-memory Bayesian ridge, the directive's Architecture A); **ForgetRidge** (RLS with forgetting factor 0.98);
**FML-dense** (no sparse structure).

### 2.5 What grows and how fast

Per version per variable: `nP·(F² + F + 2)` floats; prototype `21·(37² + 39) ≈ 29.6k` (≈ 237 KB in float64).
Modules grow as `Σ_j M_j` + spurious − merged (T5). Per-step compute is `O(J·nP·F²)` for commits and gate.
Tests cost `O(J·(K_test+1)·nP·F³)` and are triggered only on surprise. Planning costs
`H·pop·iters·J·nP·F` per decision. All are independent of the number of tasks.

### 2.6 Mapping to CAM (hypothesis; I did not read the audit, per the independence rule)

CAM's "effect model" (predicting the consequences of actions) is the natural slot for VFML. Its planner consumes
composed mechanisms. If CAM's state is not already factored into typed variables, a factorisation layer is
required. That layer is the risky component (F13), and it must itself be versioned.

---------------------------------------------------------------------------------------------------------------

## 3. Mathematical justification: what is guaranteed vs hoped (proofs in Appendix A)

| # | statement | status |
|---|---|---|
| T1 | Streaming commits to a version give exactly the batch NIG posterior on the multiset of transitions committed to it, independent of order or batching | [THM-ours] (elementary); numerically verified, Section 6.4 |
| T2 | **Context-conditional retention invariant.** If no commit or merge touches versions `(v_1..v_J)` in `[t1,t2]`, the predictor for that assignment is identical at `t1` and `t2` for every input. End-to-end error on an old context ≤ error at `t1` + P(identification ≠ that assignment)·(max loss) | [THM-ours] |
| T3 | **Factored identification bound.** With an adaptively chosen window and correct version predictives (A5): P(some variable is misidentified **and** its window carried accumulated Bhattacharyya evidence ≥ η against the chosen alternative) ≤ `(Σ_j (M_j−1))·e^{−η}`. For i.i.d. inputs: ≤ `Σ_j Σ_{v≠c_j} (E_x BC_{jv}(x))^W`. Independent of whether the joint combination was ever seen | [THM-ours] (martingale + Markov) |
| T4 | **Time-uniform false-spawn control.** Under A5 (Bayesian well-specification of the active version), for the v2 decision rule the spawn statistic is `max_u log M^{(u)}_t`, where `M^{(u)}` is the likelihood ratio of a fresh model against the active version on data since time u. Hence P(a spawn while the window is generated by the active mechanism, for any one start u) ≤ `e^{−τ_new}`, and E[#such false spawns per variable over N steps] ≤ `N·e^{−τ_new}`. T4 says nothing about spawns after a *genuine* change (those are identification errors, T3) | [THM-ours] using Ville's inequality [THM-src] |
| T5 | **Growth.** E[#modules] ≤ `Σ_j M_j^{visited}` + `J·N·e^{−τ}` + (duplicates created by identification errors after genuine changes; bounded via T3, not by T4) − merges, under A5 and A6. Any task-level (joint-context) mixture with zero error on all visited pairwise-distinguishable contexts needs ≥ #distinct visited contexts modules, i.e. up to `∏_j M_j`. **T5b (lower bound):** any learner needs `≥ Σ_j M_j log₂P_ε` bits | [THM-ours] |
| T6 | **Objective-agnostic planning.** If every mechanism is `ε_j`-accurate in TV, then for every reward in `[0,R_max]` and every policy, `|V − V̂| ≤ γ R_max Σ_j ε_j / (1−γ)²`, and the model-greedy policy is within twice that of optimal | [THM-src] simulation lemma (Kearns & Singh 2002, via a secondary source) + [THM-ours] TV subadditivity |
| T7 | **Averaging lemma.** A single least-squares model trained on two regimes with weights `π, 1−π` converges to `π f_1 + (1−π) f_2`; its error on regime 1 is `(1−π)²‖f_1−f_2‖²`. Exponential forgetting makes the error on a regime last seen Δ steps ago grow to the cross-regime error at rate `1−λ^Δ` | [THM-ours] |
| T8 | **Dense invalidation of SF/values.** If mechanism j changes, `ψ^π_i` changes for every feature i that is reachable from j in the unrolled graph within the effective horizon; for a connected graph, all of them | [THM-ours] |

**Hoped, not guaranteed** [HYP]:
- H1: fragmentation caused by misspecification (A5 false) stays bounded and merges repair it.
- H2: learned (non-random) features can be consolidated per mechanism by versioned migration without breaking T2.
- H3: variables can be discovered from raw observations.
- H4: planning cost remains affordable at CAM scale with amortised policies as caches.
- H5: active identification (choosing actions that maximise `D_B`) shortens identification windows.

---------------------------------------------------------------------------------------------------------------

## 4. Failure analysis (counterexamples)

- **F1 Continuous drift** (A2 false): a mechanism whose parameters move continuously is not a finite set of versions.
  Either the test never fires and the version averages the drift (tracking lag), or it fires repeatedly and the
  library grows linearly in time. *Test S1.* Remedy [HYP]: a random-walk (Kalman) state on the version's weights,
  chosen by Bayes factor between "jump" and "drift" models.
- **F2 Hidden variables** (A1 false): if `s_4` is unobserved and `s_5` depends on it, the versions of `s_5` become
  (version of `s_4` × version of `s_5`) combinations. Growth becomes multiplicative and attribution is wrong.
  *Test S3.* Remedy [HYP]: latent-variable structure learning (version co-occurrence → hidden parent).
- **F3 Temporal coarse-graining:** observing every k-th step composes mechanisms. The k-step map of a child depends
  on the version of every ancestor, so a sparse shift becomes dense and in-degree exceeds k. *Test S2.*
- **F4 Confounded or collinear parents:** if `s_2` and `s_3` are always correlated in the agent's data, the parent set
  is not identifiable. Composition fails as soon as a new combination breaks the correlation. Only state interventions
  or diverse contexts (an invariance test in the spirit of [PR Peters et al. 2016]) resolve it.
- **F5 Locally indistinguishable versions:** two versions that agree where the agent has acted get merged (correctly
  by Bayes). A new objective later drives the agent where they differ, and the merged model is wrong there.
  Mitigation: the archive makes the merge reversible (re-split on contradiction), but nothing can predict the
  difference before observing it.
- **F6 Composition off-support:** an unseen combination can drive a variable's parents outside every version's
  training support. Epistemic variance flags this but does not bound the error.
- **F7 Non-modular mechanisms** (collisions, many-body effects): in-degree is large and enumeration of parent sets is
  exponential. Local or sparse attention parent selection is then needed, and exact BMA is lost.
- **F8 Fast oscillation or heteroscedastic noise:** a mechanism that alternates faster than W looks like noise and
  is averaged. A change of noise level alone can trigger spurious versions.
- **F9 Uninformative behaviour:** if the agent only visits inputs where versions agree, identification is impossible
  (harmless until it matters; see H5).
- **F10 Delayed effects / non-Markov state:** this requires history variables, and in-degree inflates.
- **F11 Useless growth:** the library stores every distinct mechanism, including ones no objective will need.
- **F12 Quadratic per-module storage and fixed random features:** the exactness relies on `F²` statistics per
  (version, parent set). Low-rank or diagonal compression breaks exactness, and fixed random features limit
  expressivity in high-dimensional inputs.
- **F13 Variables are assumed given:** a learned encoder that maps observations to variables re-introduces
  representation drift. Every module downstream of an encoder change would need versioned migration.

---------------------------------------------------------------------------------------------------------------

## 5. Falsifiable predictions and the decisive benchmark

**Environment (`proto/mechworld.py`).** J = 6 continuous variables and 2-D actions. Each variable has M = 3
mechanism versions:
`s'_j = 1.2 tanh(b s_j + h(s_q) + g·a + d) + N(0, 0.03²)`, where h is a random tanh network (outside the learner's
function class), g can flip sign ("reversed controls"), and versions can change the cross-parent q (structural
change). The causal chains are `a0→s0→s2→s4→s5` and `a1→s1→s3`. Variables 2–5 are controllable only through chains.
There are 18 mechanisms but 729 joint contexts. Ground-truth parents and versions are known, so mis-attribution
is measurable.

**Stream.** 100 segments (100 task shifts) of 100 steps each. At every shift, 1 variable (or 2 with probability 0.4)
switches to another **recurring** version (sparse shift, no task labels, no boundary signal). Every learner sees the
same transitions, produced by a shared exploratory OU policy.

**Metrics.**
- Model NMSE against the true conditional mean on held-out probe rollouts, after an identification window of
  30 transitions from the target context. All learners get the same window (single-version learners absorb it into a
  copy; the MLP fine-tunes a copy for 20 steps).
- Computed for **every** previously visited context (the full R[t, i]; worst-case and per-context, not only the
  mean), for 20 **unseen combinations** of already-seen versions, and for the current context.
- Planning: normalised return `(R − R_rand)/(R_oracle − R_rand)` on unseen (combination, objective) pairs. Goals sit
  on variables 2–5, and 25-step CEM-MPC uses each learner's model. The oracle is MPC on the true mean model.
- Growth (modules, floats), purity (mis-attribution), wall-clock.

**Baselines:**
- monolithic MLP world model with reservoir replay;
- JointRidge (exact analytic ridge on the same random features, perfect memory);
- ForgetRidge;
- TML (task-level mixture with the same model class and inference machinery);
- FQI-per-task, a model-free learner given **3000 reward-labelled transitions in the evaluation task itself**.

**Predictions and refutation criteria** (fixed before the evaluation seeds 0–2 were run; tuning used seed 100 only):

| | prediction | refuted if |
|---|---|---|
| P1 growth | FML modules plateau near `Σ_j M_j^{visited}` (≤ 18) plus a small spurious excess; TML grows ≈ linearly with distinct contexts | FML modules grow with segments at a slope comparable to TML, or FML ends with > 2× the true count |
| P2 retention | FML median past-context NMSE stays near its own current-context NMSE; worst-context degradation small; better than JointRidge, ForgetRidge, MLP | FML's past-context NMSE rises steadily over checkpoints, or it is not better than MLP+replay |
| P3 composition | FML unseen-combination NMSE ≈ its past-context NMSE; TML unseen ≫ TML past | FML unseen ≥ TML unseen, or FML unseen ≫ FML past |
| P4 planning | FML ≥ 0.8 of oracle on unseen combinations and novel objectives, above MLP+replay, JointRidge and FQI-per-task | FML ≤ MLP+replay or ≤ FQI-per-task |
| P5 stress | drift → extra var-2 versions or tracking error; hidden var → var-5 versions ≈ number of (v4, v5) combinations; coarse → more versions, lower purity | (no refutation; these are predicted failures and are reported as such) |

**The single result that would refute the proposal as a direction:** P1 failing (growth tracks tasks) together with
P3 failing (no compositional advantage over TML) in this *easiest* world, which satisfies A1–A4 by construction.

---------------------------------------------------------------------------------------------------------------

## 6. Prototype results [EMP-ours] (raw JSON, logs and tables in `proto/results/`)

**What was run, in order (nothing hidden):**
1. Dev tuning on seed 100 (Appendix B).
2. The full E1/E2 protocol on seeds 0, 1, 2 with decision rule **v1** (`main_s*_v1.json`, `main_tables_v1.md`).
3. Stress tests S1–S3 with v1 (`stress_*_v1.json`, `stress_tables_v1.md`).
4. The fresh-process restart/exactness test.
5. A **well-specified check of T4**. It exposed a flaw in the v1 rule: v1 created *duplicate* versions after genuine
   switches back to a known mechanism (Section 6.3). That flaw is outside T4's null hypothesis.
6. A fix, rule **v2** (change-point-aware decision). A first v2 run used a step-2 change-point grid and still
   duplicated; instrumentation traced this to the grid. Its main runs were aborted at about segment 30; logs are in
   `results/aborted_v2_grid2/`.
7. The final v2 uses an exact change point. It was re-checked on the T4 world and replicated on E1/E2 with the same
   seeds and streams (Section 6.6), and on the stress worlds (3 seeds).

Both versions are reported. Throughout, NMSE = Σ(pred − true conditional mean)² / Σ(true mean − its average)² on 150
held-out probe transitions. Its noise floor is 0, since the true mean is the target.

### 6.1 E1 — retention, composition, growth (first run, rule v1; 3 seeds; 100 task shifts × 100 steps; final checkpoint)

Every visited context: 90–92 distinct joint contexts per seed, built from all 18 true mechanisms. The unseen
combinations are 20 per checkpoint.

| learner | modules (true mechs = 18) | stored floats, active (+archive) | current-ctx NMSE | past-ctx NMSE median / mean / worst | share of past ctx with NMSE < 0.05 | unseen-combo NMSE median / mean | id-acc past / unseen |
|---|---|---|---|---|---|---|---|
| **VFML (FML)** | **35.0 ± 1.4** | 1.03 M (+2.1 M archive) | 0.080 ± 0.075 | **0.025** / 0.034 / 0.173 | **0.86** (0.99, 0.69, 0.91) | **0.029** / 0.052 | 0.96 / 0.95 |
| TML (task-level mixture) | 102.3 ± 12.7 | 3.42 M | 0.118 ± 0.045 | 0.087 / 0.126 / 0.820 | 0.32 | 0.304 / 0.387 | 0.93 / 0.71 |
| JointRidge (exact, perfect memory) | 6 | 0.18 M | 0.329 ± 0.056 | 0.285 / 0.316 / 0.723 | 0.00 | 0.295 / 0.334 | – |
| ForgetRidge (λ = 0.98) | 6 | 0.18 M | 0.114 ± 0.020 | 0.377 / 0.455 / 2.05 | 0.00 | 0.429 / 0.486 | – |
| MLP + reservoir replay | 1 (18.6 k params + 70 k-float buffer) | 0.09 M | 0.171 ± 0.018 | 0.188 / 0.204 / 0.548 | 0.00 | 0.191 / 0.227 | – |

All values are mean ± std over seeds of per-seed statistics. "Worst" is the per-seed maximum over all visited
contexts, averaged over seeds.

**Retention over time** (contexts first visited in segments 1–10; mean NMSE at checkpoints 10/25/50/75/100):

| learner | NMSE at checkpoints 10 / 25 / 50 / 75 / 100 | max per-context degradation |
|---|---|---|
| VFML | 0.055 / 0.025 / 0.040 / 0.023 / 0.031 | 0.084 ± 0.105 (median 0.000) |
| TML | 0.087 / 0.085 / 0.086 / 0.083 / 0.079 | 0.58 ± 0.56 |
| JointRidge | 0.210 / 0.241 / 0.269 / 0.266 / 0.280 | 0.156 ± 0.011 |
| ForgetRidge | 0.276 / 0.463 / 0.400 / 0.480 / 0.427 | 1.74 ± 1.03 |
| MLP+replay | 0.151 / 0.164 / 0.179 / 0.176 / 0.189 | 0.135 ± 0.012 |

VFML's old-context error *falls* between checkpoints 10 and 100. Versions keep absorbing evidence when their
mechanism recurs, which is backward transfer through shared mechanisms. The monolithic learners degrade steadily.
VFML's non-zero worst case can only come from three sources, by deduction from T2 (an untouched version cannot
change):
- re-identification picking a different version;
- contaminating commits or merges;
- re-fitting a *misspecified* version on data from other input regions.

It cannot come from unrelated learning overwriting the version. Which of the three dominates was not measured per
context.

**Growth** (modules at checkpoints 10/25/50/75/100; seed 0):
- VFML: 16 / 23 / 27 / 31 / 34.
- TML: 10 / 23 / 48 / 70 / 87.
- Distinct contexts visited: 10 / 25 / 49 / 69 / 90.
- True mechanisms: 15 / 17 / 18 / 18 / 18.

The other seeds behave the same way (`main_curves_v1.png`). TML tracks the number of contexts, as predicted. VFML
tracks the number of mechanisms *but keeps growing slowly* after all 18 are found: about +0.12 modules per segment
against about +0.9 for TML, ending at 1.94× the true count. The surplus comes from duplicate versions of the same
mechanism (fragmentation). 54–84 merges per run partly undo it. Purity is 0.94: 6% of committed transitions sit in a
version whose majority mechanism differs.

### 6.2 E2 — planning for unseen objectives in unseen mechanism combinations (v1)

Each task is a never-visited combination of seen versions plus a random goal on 1–2 variables among 2–5, which are
reachable only through causal chains. 6 tasks per checkpoint per seed, so 18 tasks per checkpoint.
- **Score A**: per seed, Σ(R − R_rand)/Σ(R_oracle − R_rand); mean ± std over seeds.
- **Score B**: median over tasks of the per-task normalised score. It is robust to tasks where the oracle barely beats
  random. One such task pushed the per-task mean of one seed to 3.77 for VFML.

| checkpoint | VFML | TML | JointRidge | ForgetRidge | MLP+replay | FQI per task (3000 labelled transitions *in the test task*) |
|---|---|---|---|---|---|---|
| 25 (A / B) | **0.78 ± 0.07 / 0.86** | 0.13 / 0.09 | 0.07 / −0.06 | 0.17 / 0.19 | 0.26 / 0.13 | 0.65 / 0.65 |
| 100 (A / B) | **0.82 ± 0.20 / 0.98** | 0.32 / 0.07 | 0.22 / 0.05 | 0.13 / 0.05 | 0.45 / 0.13 | 0.62 / 0.83 |

Mean raw returns: oracle −17.6, VFML −23.2, FQI −28.3, MLP −36.4, TML −40.8, JointRidge −43.2, random −47.1.
Zero-shot planning with composed mechanisms, given 30 unlabelled transitions of the new world, beats a model-free
learner given 3000 reward-labelled transitions of the very task it is tested on.

### 6.3 Theory vs implementation: the T4 check found two implementation flaws (well-specified world)

`check_T4.py` draws every version from the learner's own model class and prior: i.i.d. inputs, 6 variables,
3 versions each (18 mechanisms), 50 sparse shifts × 100 steps, 3 seeds per τ. A spawn is a *duplicate* if the
mechanism it is founded on already has a version. It is a *null spawn* (T4's H0) if the whole test window came from
the active mechanism.

| rule | τ_new | duplicate spawns / run | null spawns / run (T4 bound N e^{-τ}, summed over the 6 variables) | final modules (true 18) | purity |
|---|---|---|---|---|---|
| v1 (whole-window hypotheses) | 3 / 6 | 55.3 / 54.5 (τ-invariant) | not instrumented | 38–44 | 0.997 |
| v2, change point on a step-2 grid | 3 / 6 | 12.3 / 10.0 | 0.7 / 0.3 | 26–31 | 0.998 |
| **v2, exact change point (final)** | 3 / 6 / 10 | **0 / 0 / 0** | **0 / 0 / 0** (bound 1494 / 74 / 1.36) | **exactly 18 in every run** | **0.9999** |

**Flaw 1 (v1).** After a genuine switch back to a known mechanism, the test window straddles the change.
"All from A" and "all from B" both lose to a fresh model that can fit the mixture, so "new" wins. The τ-invariance
of the duplicate count shows these are not H0 false alarms; T4 bounds those, and they would fall as `e^{−τ}`.

**Flaw 2 (v2 with a coarse change-point grid).** Instrumentation (`dup_diag.py`; output in
`results/aborted_v2_grid2/dup_diag_v2.json`) found the same pattern in every remaining duplicate:
- the true target version was among the candidates and well estimated (400–1100 transitions);
- the true change point fell between grid points;
- so every candidate split put one wrong-regime transition into the suffix. That costs a *sharp* known version
  6–173 nats and costs a *flexible fresh* model almost nothing (fresh model +20 to +34).

Exact maximisation over all τ removes the flaw. Since then, in this well-specified world, VFML allocates exactly one
version per mechanism: 18 of 18, no duplicates, no null spawns.

**General lesson [HYP, supported here].** Model comparison between a sharp old hypothesis and a flexible new one is
*asymmetric under segmentation error*: any mis-assigned point penalises the sharp hypothesis far more. Expansion
criteria in continual learning are therefore biased towards growth unless the boundary is inferred exactly. Note that
the T4 bound itself was never violated by any rule.

### 6.4 Persistence and exactness (directive §16; library of seed 0 after 10 000 transitions)

- A **fresh Python process** loaded `fml_s0_v1.npz` (feature bank regenerated from its seed and asserted
  bit-equal). It re-identified and re-predicted 20 old contexts. The **maximum absolute prediction difference against
  the training process was 0.0** (bitwise identical).
- For all 34 versions, sufficient statistics rebuilt **in batch** from the raw log and each version's provenance
  matched the incrementally accumulated ones to a **maximum relative difference of 3.1e-15**. This confirms T1,
  including the bookkeeping for change-point splits and merges.

The learned state is purely parametric: arrays of sufficient statistics. No episodic retrieval is used at
prediction time. The raw log is used only for this audit.

### 6.5 Stress tests (v1; 3 seeds × 50 shifts): the predicted failures (v2 rerun in 6.6)

| world | VFML modules (true 18) | VFML past / unseen NMSE | TML modules | TML past / unseen NMSE | JointRidge past / unseen |
|---|---|---|---|---|---|
| base (main run, checkpoint 50, for reference) | 25–29 | 0.018–0.036 / 0.020–0.053 | 48–50 | 0.06–0.11 / 0.36–0.81 | 0.23–0.30 / 0.27–0.32 |
| **coarse** (observe every 2nd step) | **50.3 ± 11.9** (var 5: 16) | 0.064 / **0.176 ± 0.134** | 81.7 | 0.132 / 0.898 | 0.344 / 0.444 |
| **hidden** (s₄ unobserved) | 36.7 ± 12.1; **var 5: 34, 8, 15 versions** for 3 true (8–9 (v₄, v₅) combinations) | 0.061 / 0.075 | 45.7 | 0.116 / 0.436 | 0.273 / 0.343 |
| **drift** (var 2 drifts continuously) | 28.3 ± 0.5; var 2: 4–5 | current 0.107 | 48.0 | current 0.159 | current 0.377 |

These confirm F2 and F3:
- **Hidden variable.** Version counts for the child of the hidden variable explode beyond even the number of
  (hidden, child) combinations, and purity falls to 0.89. Predictions stay usable, but only through fragmentation:
  the library memorises instead of explaining.
- **Coarse-graining** doubles growth and triples unseen-combination error, because a sparse shift becomes dense.

F1 did **not** materialise strongly at this drift rate: 0 → 1 → 0 over 5000 steps. The drifting variable ended with
only 4–5 versions and acceptable tracking. Faster drift remains untested.

### 6.6 Final rule (v2) on E1/E2: same seeds, same streams, same probes

JointRidge, ForgetRidge and MLP do not use the rule. Their numbers are bit-identical to Section 6.1, which confirms
that the streams, probes and evaluation are deterministic.

| learner | modules (true 18) | stored floats (incl. archive) | current-ctx NMSE | past-ctx NMSE median / mean / worst | share of past ctx with NMSE < 0.05 | unseen-combo NMSE median / mean | id-acc past / unseen | purity |
|---|---|---|---|---|---|---|---|---|
| **VFML v2** | **23.3 ± 3.9** (18, 27, 25) | **0.85 M** (0.53–0.80 M active) | **0.057 ± 0.040** | **0.025** / 0.037 / 0.276 | **0.85** (0.98, 0.65, 0.92) | **0.028** / 0.060 | 0.96 / 0.97 | 0.944 |
| VFML v1 (Section 6.1) | 35.0 ± 1.4 | 3.16 M | 0.080 | 0.025 / 0.034 / 0.173 | 0.86 | 0.029 / 0.052 | 0.96 / 0.95 | 0.940 |
| TML v2 | 83.3 ± 8.7 | 2.78 M | 0.131 | 0.080 / 0.128 / 0.798 | 0.30 | 0.297 / 0.403 | 0.92 / 0.70 | 0.915 |
| JointRidge / ForgetRidge / MLP+replay | 6 / 6 / 1 | 0.18 / 0.18 / 0.09 M | 0.329 / 0.114 / 0.171 | 0.285 / 0.377 / 0.188 (medians) | 0.00 / 0.00 / 0.00 | 0.295 / 0.429 / 0.191 (medians) | – | – |

**Growth** (VFML v2 modules at checkpoints 10/25/50/75/100):
- seed 0: 15 / 17 / **18 / 18 / 18**, exactly the number of true mechanisms, flat for the last 50 shifts, while
  TML went 44 → 74 over the same shifts;
- seed 1: 14 / 20 / 22 / 24 / 27;
- seed 2: 17 / 22 / 22 / 24 / 25.

The residual growth in seeds 1–2 (+5 and +3 over the last 50 shifts) is fragmentation from misspecification. The
true mechanisms are tanh networks outside the random-feature class. In the well-specified T4 world the same code
allocates exactly 18 of 18 (Section 6.3). Seed 1 also shows heavy switching churn (545 switch events) and the weakest
retention (65% of past contexts below 0.05). This is consistent with near-indistinguishable versions (A6/F5) but was
not analysed further.

**Retention**:
- contexts first seen in segments 1–10: NMSE 0.044 / 0.025 / 0.028 / 0.063 / 0.023 across the five checkpoints;
- max per-context degradation 0.035 ± 0.040, median 0.000;
- for comparison, TML 0.47, MLP 0.135, JointRidge 0.156, ForgetRidge 1.74.

**Planning (score A / B):**
- checkpoint 25: VFML 0.73 ± 0.20 / 0.79;
- checkpoint 100: VFML **0.93 ± 0.05 / 0.98**;
- at checkpoint 100: FQI-per-task (3000 labelled transitions) 0.62 / 0.83, MLP+replay 0.45 / 0.13, TML 0.36 / 0.22,
  JointRidge 0.22 / 0.05.
- Mean raw return: VFML −21.8 against oracle −17.6 and random −47.1.

**Persistence (v2 library, seed 0):**
- fresh-process maximum prediction difference: 0.0;
- batch vs incremental statistics: maximum relative difference 2.5e-15 over 18 versions.

**Stress tests with v2** (3 seeds × 50 shifts; `stress_tables_v2.md`):

| world | VFML modules (v2) | VFML past / unseen NMSE | TML modules | TML unseen |
|---|---|---|---|---|
| hidden s₄ | 23.3 ± 5.8; **var 5: 10.7** (true 3; (v₄, v₅) combinations 8–9); other variables exactly 3–3.3 | 0.056 / 0.066 | 32.3 | 0.466 |
| coarse (every 2nd step) | 31.0 ± 2.9 | 0.066 / **0.266 ± 0.268** | 67.0 | 0.824 |
| drift (var 2) | 22.7 ± 0.5; var 2: 3–4 | (current 0.082) | 39.3 | (current 0.171) |

v2 removes most fragmentation in the visible, well-identified variables. The structural failures remain:
- **hidden parent:** the child's versions multiply, and purity falls to 0.87;
- **coarse-graining:** composition error is 10× the base world.

### 6.7 Verdict on the pre-registered predictions (Section 5)

- **P1 growth: supported, with a caveat.**
  - v2 ends at 1.29× the true mechanism count (exactly 1.0× on seed 0); TML ends at 4.6×, tracking contexts.
  - v1 ended at 1.94×, just under the refutation line of 2×.
  - Growth after all mechanisms were found is small but not zero in 2 of 3 seeds. Bounded growth is shown only for the
    well-specified world.
- **P2 retention: supported.**
  - VFML past-context median NMSE is 0.025, 7–15× lower than MLP+replay, JointRidge and ForgetRidge.
  - Early contexts improve over time (backward transfer).
  - The worst context is not protected: per-seed worst-case NMSE 0.28 (v2) comes from identification and
    contamination errors.
  - The directive's thresholds for the share of degraded tasks are not met in every seed: seed 1 has 35% of contexts
    above 0.05.
- **P3 composition: supported.** VFML unseen-combination NMSE (0.028) ≈ past-context NMSE (0.025); TML's is 0.30,
  3.7× its own past error.
- **P4 planning: supported at checkpoint 100, missed at checkpoint 25.**
  - Checkpoint 100: VFML 0.93 (A) and 0.98 (B). Checkpoint 25: 0.73 / 0.79, below the 0.8 target.
  - VFML beats MLP+replay and FQI-per-task at both checkpoints. The FQI comparison is not compute- or data-matched:
    FQI had 100× more task-specific transitions and their rewards.
- **P5 stress: two of three predicted failures observed.** Hidden-variable explosion and coarse-graining
  degradation appeared. The drift failure did not appear at the tested drift rate.

**What these toy results do not show:**
- scale or high-dimensional inputs;
- learned features or variables that must be discovered;
- delayed effects;
- independent replication (directive Part 2 §6);
- the dense-feature ablation (FML-dense). It is implemented but was not run for lack of CPU time.


---------------------------------------------------------------------------------------------------------------

## 7. Roadmap [PLANNED] — ordered by which open assumption each step removes

1. **Independent replication** of Section 6 by a non-X3 agent, using `proto/run_all.sh` (directive Part 2 §6).
   Adversarial targets:
   - the identification protocol (30 free transitions from the target context);
   - the shared exploration policy;
   - misspecification-driven fragmentation (Section 6.2).
2. **Misspecification-robust allocation (H1).** The well-specified case is solved: exactly 18 of 18 (Section 6.3).
   The open problem is fragmentation when the mechanisms lie outside the feature class (23–27 modules for 18 in
   seeds 1–2). Replace the hand-set noise prior with a principled tempered or "safe" likelihood for the spawn and
   merge tests, and test a growing feature basis per mechanism (item 5).
3. **Drift vs jump (F1).** Give each version an optional random-walk weight model and choose between "drift" and
   "new version" by an exact Bayes factor (Kalman marginal likelihood).
4. **Hidden parents (F2).** When the versions of two variables co-switch beyond chance, propose a latent discrete
   parent. Test on the `hidden` stress world: the target is var-5 modules ≈ 3, not ≈ number of (v4, v5) combinations.
5. **Learned features with versioned migration (H2).** Learn one basis per variable family, shared across its
   versions, during slow consolidation. A new basis is accepted only if it reproduces every archived version's
   predictions on its archived inputs within tolerance; otherwise it is kept as an additional parent-set hypothesis.
   This tests the directive's Architecture D *inside* the mechanism factorisation.
6. **Active identification (H5).** Choose identification actions that maximise the expected Bhattacharyya
   distance between candidate versions. The prediction is that identification windows shrink by more than 2×.
7. **CAM integration study.** Map CAM's state onto typed variables. Measure the in-degree and the
   recurring-version statistics of real CAM effect data before building anything (F7, F13).

---------------------------------------------------------------------------------------------------------------

## Appendix A — Proofs

**T1.** For a version with committed index set I, the NIG posterior depends on the data only through
`S_I = Σ_{t∈I} (φ_tφ_tᵀ, φ_t y_t, y_t², 1)` (conjugacy). Addition in `R^{F×F} × R^F × R × R` is commutative and
associative, so every order and batching of commits yields the same `S_I`. Hence it yields the batch posterior. In
floating point, the difference is bounded by the usual summation error, `|ΔS| ≤ (n−1)u Σ|s_t|` with u the unit
roundoff. Measured: Section 6.4. ∎

**T2.** The predictor for assignment `(v_1..v_J)` is a deterministic function of the feature bank (immutable;
checked on load) and of `{S_{j,v_j}}` and the hyper-parameters. If none of these change in `[t1,t2]`, the function is
unchanged; it is bit-identical given the same numerical library and thread configuration. For end-to-end error, let
`A` be the event that identification at `t2` returns `(v_1..v_J)`. Then
`E[loss_{t2}] ≤ E[loss_{t2} | A] + P(Aᶜ)·L_max = loss_{t1}(v) + P(Aᶜ)·L_max`. New versions cannot change the predictor
of `v`; they can only change `P(Aᶜ)`. ∎

**T3.** Fix variable j with true version `k*` and an alternative `k`. Let inputs `x_t` be predictable (chosen from the
past) and let `y_t ~ p_{k*}(·|x_t)`. Define `r_t = √(p_k(y_t|x_t)/p_{k*}(y_t|x_t))` and
`β_t = E[r_t | F_{t−1}, x_t] = BC_k(x_t) ≤ 1`. Then `Z_t = Π_{s≤t} r_s/β_s` is a non-negative martingale with
`E[Z_W] = 1`. On the event `{Π_t β_t ≤ e^{−η}}` (accumulated Bhattacharyya distance ≥ η):
`{LR_W ≥ 1} = {Π r_t ≥ 1} ⊆ {Z_W ≥ e^{η}}`. Markov then gives `P(LR_W ≥ 1, Πβ ≤ e^{−η}) ≤ e^{−η}`. A union bound
over alternatives and variables gives the first claim. For i.i.d. `x_t`, `E[Π r_t] = (E BC(x))^W` and
`P(LR_W ≥ 1) ≤ E[√LR_W]`. The number of terms is `Σ_j (M_j−1)`, and nothing depends on whether the *joint* context
was observed before. The bound assumes the library predictives equal the true conditionals (A5 and enough data). With
estimated predictives, the bound holds for the identification test between the library models only if the data are
drawn from the k* predictive; misspecification adds a term that I do not bound. ∎

**T4.** Fix an absolute start time u at which the active version is `cur` and let `D_{<u}` be all data assigned to
it before u. Under Bayesian well-specification, the active version's posterior predictive
`p_cur(y_t | x_t, D_{<u}, y_{u:t−1})` is the true conditional law of `y_t` (H0: no change since u). The fresh-prior
sequential predictive `q` is proper, so `M^{(u)}_t = Π_{r=u}^{t} q(y_r|·)/p_cur(y_r|·)` is a non-negative
martingale with `M^{(u)}_{u−1} = 1`. Ville's inequality gives `P(sup_t M^{(u)}_t ≥ e^{τ}) ≤ e^{−τ}`. In the v2 rule a
spawn requires `max_τ [log p(win[:τ]|cur) + log q(win[τ:])] − log p(win|cur) > τ_new`. By the chain rule this equals
`max_τ log M^{(s+τ)}_t`, where s is the window start, because committed plus pending data before `s+τ` are exactly
`D_{<s+τ}`. A union bound over the at most N distinct start times gives `E[#false spawns] ≤ N e^{−τ}`. The v1 rule
compared a fresh model with whole-window hypotheses only. Its spawn statistic is also `log M^{(s)}`, so the bound
still holds under H0. The difference is that v1 chose "new" too often *after genuine switches to known versions*,
which is outside H0 (Section 6.3). ∎

**T5.** Modules = visited true versions that were detected + false spawns − merges. Under A6 a genuinely new version
can at worst be missed, which adds no module. T4 bounds the false spawns. For TML: two distinguishable joint contexts
assigned to one module cannot both have zero error (the module predicts one conditional), so the module count is at
least the number of distinct visited contexts. **T5b:** choose each version from a 2ε-packing of size `P_ε` of the
mechanism class. There are `P_ε^{Σ M_j}` libraries, and a learner that answers future queries within ε must map them
to distinct memory states, so `b ≥ Σ_j M_j log₂ P_ε`. ∎

**T6.** Product measures satisfy `TV(⊗_j p_j, ⊗_j q_j) ≤ Σ_j TV(p_j, q_j)` (couple each coordinate optimally; the
joint coupling disagrees only if some coordinate does). Simulation lemma: `V^π − V̂^π = γ(I − γP̂_π)^{−1}(P_π − P̂_π)V^π`.
With `‖(I−γP̂_π)^{−1}‖_∞ ≤ 1/(1−γ)` and `|∫(p−q)V| ≤ TV·span(V) ≤ ε R_max/(1−γ)`, this gives
`|V − V̂| ≤ γ ε R_max/(1−γ)²` for every reward and every policy. Comparing the model-greedy policy with the optimal
policy doubles the bound. The bound needs ε uniform over the state–action pairs the policies visit; F6 is precisely
the case where that fails. ∎

**T7.** Minimise `π‖f−f_1‖² + (1−π)‖f−f_2‖²` in `L²(μ)` (same input law, f in a class containing both). The first-order
condition gives `f* = πf_1 + (1−π)f_2`, so `‖f*−f_1‖² = (1−π)²‖f_1−f_2‖²`. With RLS forgetting λ, the weight of a
regime last seen Δ steps ago is `∝ λ^Δ`, which gives the stated rate. ∎

**T8.** `ψ^π_i(s,a) = Σ_t γ^t E[φ_i(s_t)]`. If `φ_i` depends on variable i and i is a descendant of j at unrolled depth
d, a change of `p_j` changes the law of `s_t` for `t ≥ d+1`, generically changing `ψ_i`. ∎

## Appendix B — Reproduction

**Files** (all under `proposals/X3/proto/`):

| file | role |
|---|---|
| `mechworld.py` | environment, stream generator, exploration policy |
| `fml.py` | VFML, plus the TML / JointRidge / ForgetRidge / FML-dense variants |
| `baselines.py` | MLP+replay, CEM-MPC, FQI-per-task |
| `run_main.py` | E1 and E2 |
| `run_stress.py` | S1–S3 |
| `test_persistence.py` | fresh-process restart and exactness check |
| `summarize.py` | tables and figure |
| `run_all.sh` | every command used |
| `dev_diag.py` | the dev-seed prior sweep |

Runs:
- Compute: CPU lane `taskset -c 48-55,96-103`, one thread per process. The lane was shared with other teams' jobs
  (load average 70–90), so wall-clock numbers are inflated and only comparable *within* a run.
- Seeds: 0, 1, 2 for evaluation; 100 for development. Every hyper-parameter choice was made on seed 100.

**Hyper-parameters** (shared by all MechLibrary variants):
- Features: 32 random Fourier features, lengthscale 0.8, plus bias and linear terms (F = 37, zero-padded).
- Parent sets: all `|P| ≤ 2` (21 sets) with prior mass ½ on size 1 and ½ on size 2.
- NIG prior: α = 1e-3, a0 = 20, b0 = 0.05 (prior mean noise σ ≈ 0.05).
- Commits: window W = 20, commit batch 10.
- Gate: surprise threshold z² > 9 or every 12 steps; minimum test window 6.
- Thresholds: τ_new = 10, τ_switch = 5, τ_merge = 0; merge round every 150 steps.
- Decision rule v2 (`cp_decide=True`): exact change point over every τ, candidate ranking on the 8 most recent
  transitions. Rule v1 (`cp_decide=False`): whole-window hypotheses, split on a step-2 grid.
- TML: new-context hypothesis uses a power prior κ = 0.05 × the current version, merging disabled (see the dev note
  below). ForgetRidge λ = 0.98.
- MLP: 2×128 SiLU, Adam 1e-3, batch 64 (half replay with reservoir 5000, half recent 150), one step per environment
  step; 20 fine-tune steps on the identification window.
- CEM: horizon 8, population 128, 16 elites, 3 iterations, 25-step episodes.
- FQI: 300 RFF, γ = 0.9, 40 iterations, 25 discrete actions, 3000 labelled transitions.

**Storage note for the coordinator:** `results/fml_s0_v{1,2}.npz` (8.1 MB and 4.3 MB) and `*_raw.npy`
(1.1 MB each) are the saved libraries and transition logs used by the restart test. They are regenerable by
`run_all.sh` and can be left out of a commit.

**Development record (seed 100 only)**:
1. With a weak noise prior (a0 = 2, b0 = 2.5e-3), FML fragmented heavily: 36 modules for 17 true mechanisms after
   12 segments, purity 0.99. The cause was diagnosed: same-mechanism versions had merge log-Bayes factors of −8 to
   −118. With ~40–100 points and 37 features, each version fits its own input region almost exactly. The joint fit
   is worse, because the true tanh mechanisms are outside the model class, and a weak noise prior turns that small
   misfit into decisive evidence. A strong noise prior (a0 = 20, b0 = 0.05) cut this to 21 modules (purity 0.984);
   a0 = 50 gave 20 (purity 0.966); more features (48, lengthscale 0.6) gave 19 (purity 0.961). I chose a0 = 20,
   b0 = 0.05. This is a *misspecification patch*, not a guarantee (H1). Raw output:
   `results/dev_prior_sweep_s100.txt`.
2. TML with merging enabled collapsed distinct joint contexts into one (purity 0.79 after 8 segments). The Occam
   saving from sharing 5 unchanged mechanisms outweighs the misfit of the 1 changed mechanism. This is a structural
   weakness of task-level hypotheses under sparse shift. To give TML its best chance, merging is disabled for it.
   TML with a fresh-prior new-context hypothesis almost never spawned (1 module in 4 segments), because refitting 6
   mechanisms from 6–20 points pays a large Occam cost; the κ = 0.05 transfer prior fixes this.
3. The dev run with the old prior (`results/dev_s100_oldprior.json`, 30 segments) gave planning scores of FML 0.97,
   TML 0.43, ForgetRidge 0.67, FQI 0.77, MLP −1.21, JointRidge −2.21 (only 3 tasks; not used for any claim).

## Appendix C — References (each checked against the publisher's or arXiv page this round; see `refs_verified.md`)

- [PR] Schölkopf, Locatello, Bauer, Ke, Kalchbrenner, Goyal, Bengio. Toward Causal Representation Learning. *Proc. IEEE* 109(5), 2021 (arXiv 2102.11107). The Sparse Mechanism Shift hypothesis.
- [PR] Parascandolo, Kilbertus, Rojas-Carulla, Schölkopf. Learning Independent Causal Mechanisms. *ICML 2018*, PMLR 80.
- [PR] Goyal, Lamb, Hoffmann et al. Recurrent Independent Mechanisms. *ICLR 2021* (arXiv 1909.10893).
- [PR] Bengio, Deleu, Rahaman et al. A Meta-Transfer Objective for Learning to Disentangle Causal Mechanisms. *ICLR 2020* (arXiv 1901.10912).
- [PR] Barreto, Dabney, Munos et al. Successor Features for Transfer in Reinforcement Learning. *NeurIPS 2017* (arXiv 1606.05312).
- [PR] Nagabandi, Finn, Levine. Deep Online Learning via Meta-Learning: Continual Adaptation for Model-Based RL. *ICLR 2019* (arXiv 1812.07671). CRP-prior mixture of dynamics models.
- [PR] Xu, Ding, Zhu et al. Task-Agnostic Online RL with an Infinite Mixture of Gaussian Processes. *NeurIPS 2020* (arXiv 2006.11441).
- [PP] Adams, MacKay. Bayesian Online Changepoint Detection. arXiv 0710.3742, 2007.
- [PR] Gershman, Blei, Niv. Context, learning, and extinction. *Psychological Review* 117(1), 2010. Cited only for latent-cause inference, extinction and renewal.
- [PR] Friedman, Murphy, Russell. Learning the Structure of Dynamic Probabilistic Networks. *UAI 1998* (arXiv 1301.7374).
- [PR] Pitis, Creager, Garg. Counterfactual Data Augmentation using Locally Factored Dynamics. *NeurIPS 2020* (arXiv 2007.02863).
- [PR] Wang, Xiao, Xu, Zhu, Stone. Causal Dynamics Learning for Task-Independent State Abstraction. *ICML 2022* (arXiv 2206.13452).
- [PR] Mendez, Eaton. Lifelong Learning of Compositional Structures. *ICLR 2021* (arXiv 2007.07732).
- [PR] Kessler, Ostaszewski, Bortkiewicz et al. The Effectiveness of World Models for Continual RL. *CoLLAs 2023* (arXiv 2211.15944).
- [PR] Liu, Fu, Du, Lee, Lin. Continual Reinforcement Learning by Planning with Online World Models. *ICML 2025* (arXiv 2507.09177). Follow-The-Leader online world model + MPC; "immune to forgetting by construction". Whether its updates are closed-form was not confirmed.
- [PR] Kearns, Singh. Near-Optimal Reinforcement Learning in Polynomial Time. *Machine Learning* 49, 2002. Simulation lemma (attribution confirmed only via a secondary source; the proof is restated in Appendix A).
- [PR] Kearns, Koller. Efficient Reinforcement Learning in Factored MDPs. *IJCAI 1999*.
- [PR] Howard, Ramdas, McAuliffe, Sekhon. Time-uniform, nonparametric, nonasymptotic confidence sequences. *Ann. Statist.* 49(2), 2021 (arXiv 1810.08240). Ville's inequality.
- [PR] Rahimi, Recht. Random Features for Large-Scale Kernel Machines. *NIPS 2007*.
- [PR] Peters, Bühlmann, Meinshausen. Causal inference by using invariant prediction. *JRSS-B* 78(5), 2016 (arXiv 1501.01332).
- [PR] Milan, Veness, Kirkpatrick et al. The Forget-me-not Process. *NIPS 2016*.
- [PR] Jerfel, Grant, Griffiths, Heller. Reconciling meta-learning and continual learning with online mixtures of tasks. *NeurIPS 2019* (arXiv 1812.06080).
- [PR] Seitzer, Schölkopf, Martius. Causal Influence Detection for Improving Efficiency in RL. *NeurIPS 2021* (arXiv 2106.03443).
- [PR] Shapiro, Preguiça, Baquero, Zawirski. Conflict-free Replicated Data Types. *SSS 2011* (bibliographic record only).
- [PR] Kirkpatrick, Pascanu, Rabinowitz et al. Overcoming catastrophic forgetting in neural networks. *PNAS* 114(13), 2017 (bibliographic record only).

Related work that VFML is closest to, and how it differs:
- **Task-level online mixtures** (MOLe, the infinite GP mixture, Forget-me-not, DP mixtures of meta-learned priors).
  These are the TML ablation here: one latent cause per *whole* dynamics or task. VFML puts one latent cause per
  *mechanism*.
- **Independent-mechanism architectures** (ICM, RIMs, the meta-transfer objective). These learn modular neural
  mechanisms by gradient descent, without per-mechanism versioning or exact retention.
- **Causal and factored dynamics for RL** (CDL, CoDA, causal influence detection, factored E3). These are
  structure-learning ideas VFML reuses. They do not address continual versioning.
- **Planning with an online FTL world model** (Liu et al. 2025) is the closest continual-RL baseline in spirit.
  Its model is a single online model, which by T7 averages mechanism regimes unless they are separated by its features.
  **A direct comparison is [PLANNED].**
