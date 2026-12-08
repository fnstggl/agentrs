# X2 — LACE: Lazily-instantiated, Additive, Conjunctive, Exact learning

*Team ARCH-X2 (independent architecture discovery, Round 1). Brief: DIRECTIVE Part 2 §2 and §4. Written without
reading `lit/`, `theory/`, `audit/`, other proposals or `kb/claims.md`. Every claim is tagged per README rule 5.
Prototype: `proto/` (numbers in §6 come from `proto/results/SUMMARY.md`, produced by `proto/summarize.py`).*

---

## 0. Thesis in one paragraph

Catastrophic forgetting is **path dependence of a lossy persistent state**: SGD folds each experience into θ with a
non-commuting update, and θ is not a sufficient statistic of the past. The structural fix is to make the persistent
state a **commutative monoid (in fact an abelian group) of sufficient statistics**, so that learning is literally
addition: order-invariant, mergeable across processes, exactly retractable, joint-training-equivalent by
construction. The Pitman–Koopman–Darmois theorem says this is possible with *bounded* state only for
exponential-family (log-linear) models over a *fixed* statistic. LACE accepts that constraint and moves all
expressivity into the choice of statistic: a **fixed, data-independent, infinite dictionary of sparse conjunctive
features** (one binary feature per joint value of every ≤k-subset of input variables, the CMAC/tile-coding/SDM
lineage), **instantiated lazily** (provably exact: Thm 3), with **structure learning by Bayesian evidence computed
from the same statistics** (retroactive, so the representation evolves without invalidating anything), and
**contradiction handled by forking latent contexts instead of overwriting** (persistent-data-structure versioning,
exact reassignment because the state is a group). Knowledge is parametric (a fixed-size table of conjugate
parameters per mechanism, no stored examples needed at inference), generalises compositionally to unseen
combinations of seen sub-configurations, and grows with the number of *mechanisms × cells*, not with experience
or tasks. Its hard limits are equally explicit: interactions of order > k and new derived variables need a slow,
ledger-backfilled promotion step (tested here: it works on a toy, at a history-proportional cost), the single-group
readout is brittle when the needed order is missing (0.67 held-out accuracy vs 0.95 / 0.98 for additive-ridge / joint-MLP
baselines in Exp A2 until promotion fires), and the candidate statistics grow as O(V^k) even though the active model grows only with the number
of mechanisms.

---

## 1. Answers to DIRECTIVE Part 2 §2

**Q1. What fundamentally causes catastrophic forgetting?**
Let the persistent state after a stream be σ_t = U(σ_{t−1}, z_t). Forgetting relative to joint training occurs iff
σ_T differs from the state a batch learner would compute from the *multiset* {z_1..z_T}. Two ingredients are both
necessary: (a) **non-sufficiency** — σ (for a network: θ plus optimiser moments) discards information about past
losses that is later needed, and (b) **non-commutativity** — U(U(σ,a),b) ≠ U(U(σ,b),a), so the discarded
information depends on order and is biased toward the past (recency). Gradient interference, representation drift,
and optimiser-state effects are all mechanisms of (b) acting on a non-sufficient (a). For linear regression trained
to convergence task by task, the damage is a function of the geometry of the task data subspaces (analysed by Evron
et al., COLT 2022 [PR; content not re-read in this round]). A *capacity* limit is a separate phenomenon: with too
little state any learner must lose information (Thm 6), but a commutative learner loses it **symmetrically in time** (aliasing), not by recency.
[THM-ours for the decomposition; proofs in App. A]

**Q2. Can knowledge be represented so that learning is inherently additive?**
Yes — exactly when the state is a monoid homomorphism of the data multiset, σ = ⊕_t s(z_t) (Thm 1). Then
"forgetting relative to joint training" is identically zero under every ordering. Additive *and* exact *and*
bounded forces (by Pitman–Koopman–Darmois, Koopman 1936 [THM-src]) a model log-linear in a fixed statistic T(x,y).
In finite spaces this has a concrete form: a conditional probability table on parent set S has the (x_S, y) count
table as its exact sufficient statistic, so a Bayesian average over many candidate parent sets needs only the union
of these tables — whereas any model that *adds* contributions of several groups needs their cross-co-occurrence
statistics as well (App. A.2) [THM-ours]. So additive learning is possible, but
*the representation that makes it possible must be fixed in advance* — the design question becomes which fixed
statistic is rich enough. LACE's answer: all low-order conjunctions, lazily instantiated, with evidence deciding
which ones matter. [THM-ours, App. A]

**Q3. Can nonlinear neural computations be updated with exact functional preservation?**
In general no. For f(x;θ) nonlinear in θ, keeping outputs on old inputs fixed confines θ to a level set; a step in
the Jacobian null space preserves them only to first order (error ½δᵀH_iδ), and with P parameters the null space of
n·d_out independent constraints is exhausted after ≈P/d_out points, after which no direction is free [THM-ours,
elementary]. Exact preservation holds only for (i) structurally isolated modules whose inputs and routing are also
frozen, (ii) function-preserving reparametrisations (e.g. adding units with zero outgoing weight — exact until they
are trained), or (iii) models linear in their learned parameters over a frozen nonlinear dictionary. LACE takes
(iii) and argues *preservation is the wrong target*: the right target is exact **joint re-optimisation** (old
outputs may change, but only to what joint training on all evidence would produce — which also permits correct
revision of wrong beliefs).

**Q4. Can an intelligence accumulate knowledge without proportional parameter growth?**
Only for compressible streams. Thm 6 (Fano): recalling n independent random bits with average error ε needs ≥
n(1−h(ε)) bits of state, so incompressible knowledge must grow linearly [THM-ours, standard]. For streams generated
by few reusable mechanisms, LACE's *active* model is (number of mechanisms) × (cells per mechanism) and is
independent of the number of tasks; total stored statistics are bounded by the dictionary and saturate (§6, Exp A,
growth runs) [EMP-ours].

**Q5. Can new capabilities emerge through composition rather than memorisation?**
Yes, in a precise sense: a factored model generalises to every joint configuration whose relevant sub-configurations
(the cells of each mechanism) have been seen, even if the joint configuration never was. In Exp A 94.7% of held-out
test inputs are joint configurations never seen in training, and LACE predicts them as well as seen ones [EMP-ours].
Multi-step composition (planning over learned mechanisms to reach unseen goals) is the intended next layer
[PLANNED]. Composition of *functions of functions* requires derived variables (§2.5) — open.

**Q6. Can representations evolve without invalidating previously learned knowledge?**
Yes for three kinds of evolution, no in general. Exact: (1) **re-weighting/selection** of dictionary groups by
evidence — recomputed from the statistics, retroactively over all history (Thm 4); (2) **lazy instantiation** of new
cells (Thm 3); (3) **promotion of new groups / derived variables with backfill** from an append-only log (exact; the
resulting state equals one that had the group from the start). Not exact: any gradient-trained encoder whose outputs
feed the statistics — its change invalidates every statistic computed from it unless versioned and backfilled
(§2.5). The directive's worry that zero-padding old statistics is wrong is correct in general; Thm 3 gives the exact
condition under which it is right (the new feature vanished on every past input).

**Q7. What would an architecture designed from scratch for indefinite learning look like?**
A **ledger plus a fold**: an append-only, checksummed log of raw experience (cheap, never used at inference) and a
deterministic, commutative fold of that log into sufficient statistics over a fixed dictionary; a predictor that is a
pure function of the statistics; structure learned by evidence; contradictions resolved by forking versions; rare,
validated, backfilled schema extensions. Every model state is reproducible bit-for-bit from the log, mergeable across
agents, and revertible. That is LACE (§2).

**Q8. Mathematical structures from outside ML that change the problem.**
(i) *Commutative monoids / CRDTs* (Shapiro et al., SSS 2011 [PR]): learning as a conflict-free replicated data type
gives order invariance, multi-process merge and crash recovery for free. (ii) *Abelian groups*: exact unlearning and
exact re-assignment of evidence between contexts. (iii) *Persistent data structures* (Driscoll et al., JCSS 1989
[PR]): contexts as versions with shared structure. (iv) *Pitman–Koopman–Darmois* [THM-src]: tells us exactly what
bounded exact memory can and cannot be. (v) *Bayesian network scoring* (Cooper & Herskovits, ML 1992; Heckerman et
al., ML 1995 [PR]): the Dirichlet-multinomial evidence is an MDL code length computable from counts, which turns
mechanism discovery into a function of additive statistics. (vi) *Sparse distributed memory / CMAC / tile coding*
(Kanerva 1988 [book, partially verified]; Albus 1975 [PR]): fixed sparse dictionaries with additive counters —
LACE is SDM with exact Bayesian readout and structure selection. (vii) *Latent-cause models of extinction*
(Gershman, Blei & Niv, Psych. Rev. 2010 [PR]): new evidence that contradicts old associations creates a new latent
cause rather than erasing the old one — the behavioural signature (renewal) we reproduce as "recurrence recall".
(viii) *Sketches* (count-min, Cormode & Muthukrishnan 2005 [PR]) and *feature hashing* (Weinberger et al., ICML 2009
[PR]): bounded-memory approximate statistics whose error is order-invariant aliasing, i.e. interference bounded by
design. HDC/VSA and tensor-product representations (Kleyko et al. 2022; Plate 1995; Smolensky 1990 [PR]) are the
dense, fixed-width end of the same continuum: superposition with crosstalk ~ √(n/D); LACE is the sparse,
zero-crosstalk end, and modern Hopfield networks (Ramsauer et al., ICLR 2021 [PR]; Bricken & Pehlevan, NeurIPS 2021
[PR]: attention ≈ SDM) are its non-parametric (one slot per item) counterpart.

**Challenge to the directive's hybrid (Architecture D).** A growing *learned* feature map plus analytic readout
fights the PKD constraint head-on: every encoder change invalidates the statistics, and the cross-covariances between
new and old features over past data do not exist. We propose to invert the roles: keep the persistent core's
dictionary data-independent (so growth is exact, Thm 3), make "representation learning" mean *selecting and
re-weighting* within that dictionary from statistics (exact and retroactive), and confine gradient-trained encoders
to versioned, immutable front-ends whose releases are backfilled from the log. Also, a dense Gram matrix over random
features (O(D²)) is a poor use of memory: in Exp A an exact ridge on 4096 frozen random-ReLU features (17.0 M stored
numbers) reaches 0.845 held-out accuracy after 10 tasks and 0.990 after 100, LACE (0.15 M numbers) 0.981 and 1.000
(§6.2) [EMP-ours]. Exact analytic learning is necessary but not sufficient; *which* statistic is kept decides
transfer.

---

## 2. LACE specification

### 2.1 Persistent state (everything that survives a restart)

| component | content | algebra | size |
|---|---|---|---|
| Schema / encoder version | input variables v_1..v_V, cardinalities (continuous variables quantised at R fixed resolutions, each resolution a variable), max order k | immutable | O(V) |
| Dictionary 𝒟 (implicit) | one binary feature per (S, c): S ⊆ [V], \|S\| ≤ k, c a joint value of x_S | fixed, data-independent | never materialised |
| Statistics | for each output j, context κ and **instantiated** feature (S,c): conjugate sufficient statistics of y_j in that cell (categorical: counts N[κ,j,S,c,·]; real-valued: n, Σy, Σy²) | abelian group (+, −) | ≤ #visited cells × outputs × K × contexts |
| Structure scores | per (j, κ, S): log evidence L[j,κ,S] (Dirichlet-multinomial / Normal-Gamma marginal likelihood) — a cache, recomputable from statistics | updated incrementally | O(#groups × outputs × contexts) |
| Context registry | per output: contexts with block counts (Chinese-restaurant-process state) | append-only | tiny |
| Experience ledger (optional, required only for §2.5) | append-only raw (x, y, time) records with checksums | append-only log | O(n) on disk, never read at inference |

Integer counts make the fold **bitwise** reproducible (floating-point addition is not associative; integer addition
is), which the restart/merge checks exploit (§6.1).

### 2.2 Forward computation

For input x and output j, with the active context κ (§2.3, rule 3):

  p(y_j = v | x) = Σ_S w_{jκS} · (N[κ,j,S,c_S(x),v] + β) / (N[κ,j,S,c_S(x),·] + Kβ),
  w_{jκS} = softmax_S(L[j,κ,S] + log π(S)).

This is a two-layer network whose hidden layer is the fixed sparse conjunctive code (exactly one active unit per
group) and whose output weights are posterior means — a Bayesian model average over candidate mechanisms
(parent sets). In the prototype only the top-8 groups per output are evaluated (w of the rest < 10⁻⁶ in practice).
Inference cost: O(#candidate groups) to compute cell indices + O(top) look-ups per output.

### 2.3 Learning rules

1. **Fast path (every sample): addition.** N[κ,j,S,c_S(x),y_j] += 1 for all candidate groups S. Order-invariant,
   O(G·d_out) per sample with G = #candidate groups.
2. **Structure (every sample, incremental):** L[j,κ,S] += log p(y_j | c_S(x), N before the update) — the chain rule
   makes the running prequential log-loss *equal* the exact log marginal likelihood (no approximation). Structure
   posteriors therefore always reflect *all* history; changing which mechanism explains output j is a retroactive
   re-reading of the statistics, not a new optimisation that could forget.
3. **Context assignment (per block of W samples, no task boundaries):**
   log p(block | κ) = logsumexp_S L_S(N_κ + M) − logsumexp_S L_S(N_κ) (closed form) for each existing context and
   for an empty one; commit the block's counts M (pure addition) to the MAP context under a CRP prior
   (n_κ for existing, α for new). Novel cells are predicted near-uniformly by every context, so novelty does not
   fork; contradiction yields a log-likelihood ratio growing ~linearly in the number of contradicting samples, so a
   fork occurs after ≈ log(n_κ/α)/KL samples (Prop. 5). Because statistics form a group, a mis-assigned block can be
   moved **exactly** (subtract from one context, add to another).
4. **Slow path ("sleep", rare): schema extension.** Promote a new group (order k+1) or a derived variable
   u = h(x) (h an immutable snapshot, e.g. a frozen LACE predictor or a versioned neural encoder) when its evidence
   gain on the ledger exceeds its description-length cost; **backfill** its statistics from the ledger, so the
   post-promotion state equals the state of a learner that had the feature from the start (exact). Demote groups
   with negligible posterior from the *active* candidate set (statistics archived, reversible). Prototype
   (`proto/lace_promote.py`): every 5 tasks, for each output, the greedy Bayesian-network move "MAP parent set + one
   variable" is scored on the ledger and promoted if it gains ≥ 3 nats; promoted groups are then updated by
   addition like all others.

### 2.4 What grows and how fast

* Statistics: ≤ Σ_S min(#cells(S), n) per output per context — bounded by the dictionary, saturating once the
  reachable cells are visited. Prototype: dense pre-allocated arrays, but reported sizes count only instantiated
  cells (what a lazy hash-map would store).
* Active model (what inference actually uses): Σ_j #cells(MAP group of j) × K — proportional to the number of
  mechanisms, independent of #tasks (§6).
* Contexts: + one statistics copy per genuine regime change *per affected mechanism only* (forks are per output).
* Candidate groups: C(V,≤k) — polynomial of degree k in V. **This is the main scaling cost** (§4, F3).
* Ledger: linear in experience, on disk only; can be dropped if schema extension is disabled (then everything above
  remains exact, but new groups start from scratch).

### 2.5 Where gradient-trained networks fit

Perception (pixels, text) cannot be handled by conjunctions of raw inputs. LACE's contract for any learned encoder
e_v: **releases are immutable and versioned**; a new release defines *new* variables (new groups) that are
backfilled from the ledger before they enter the evidence competition; old releases are retained while any MAP
structure depends on them. This is the retention invariant for immutable pathways: a prediction is a function of
(statistics, schema, encoder releases); all three are immutable or append-only, so re-evaluating an old input after
a restart reproduces the old output bit-for-bit unless the statistics changed — and statistics only change by
evidence about cells that input touches, or by the structure posterior (Prop. 4).

---

## 3. Mathematical justification (guaranteed vs hoped)

Proofs are in Appendix A. "Guaranteed" means: under the stated assumptions, with exact arithmetic (integer counts
satisfy this exactly).

| # | statement | status |
|---|---|---|
| T1 | Additive state ⇒ order invariance, joint-training equivalence, shard mergeability; group ⇒ exact retraction | [THM-ours], trivial but load-bearing; verified bitwise §6.1 |
| T2 | Bounded, exact, additive ⇒ log-linear (exponential family) in a fixed statistic | [THM-src] PKD for i.i.d. families with parameter-independent support; transfer to conditional models is [HYP] |
| T3 | Lazy instantiation: ridge/Bayesian solution over an infinite fixed sparse dictionary = solution over instantiated features with zero weight elsewhere; zero-padding is exact iff the new feature vanished on all past inputs | [THM-ours]; verified numerically (§6.1: max deviation ≤ 3.7e−15) |
| T4 | Retroactive structure learning: group evidence and posterior are exact functions of the statistics | [THM-ours] (conjugacy) |
| P4 | Locality: with fixed structure, data that touch no cell of x leave p(·\|x) bitwise unchanged; with BMA, ‖Δp(·\|x)‖₁ ≤ 2·TV(Δw) + Σ_S w_S ‖Δp_S‖₁ (only touched cells contribute) | [THM-ours] |
| P5 | Fork delay ≈ log(n_κ/α)/KL(new‖old) contradicting samples; novelty alone does not fork | [THM-ours] heuristic bound (assumes per-sample log-likelihood ratios ≈ KL); [EMP-ours] §6.3 |
| T6 | Fixed-size perfect continual learning is impossible for incompressible streams (Fano) | [THM-ours, standard] |
| H1 | Real CAM state/action/effect variables are generated by sparse low-order mechanisms, so k ≤ 3 suffices for most of them | [HYP] — must be audited on CAM data |
| H2 | Evidence-based promotion with backfill finds needed higher-order groups | [EMP-ours] on toy A2 (one greedy step, order 3→4); derived variables and cost at scale untested [HYP] |
| H3 | Planning over a LACE world model yields positive forward transfer to unseen objectives | [HYP] |

What is **not** guaranteed: that the dictionary contains the right features (inductive bias, F1/F2); that
structure posteriors are causal (they are predictive; causal identification needs interventions or invariance across
contexts); that contexts are not over-split (F5); any bound on the *approximation* error of the best order-k model.

---

## 4. Failure analysis

* **F1 — interactions of order > k (observed).** A mechanism depending jointly on k+1 variables is not representable
  by any single group; BMA over order-k groups plateaus at 0.669 held-out accuracy in Exp A2, and — although the
  learner is exactly joint-equivalent — its *measured* forgetting is 1.5 pp mean / 13.7 pp worst, because the
  structure posterior keeps switching between equally wrong approximations (joint-equivalence ≠ no forgetting under
  misspecification). An additive multi-group readout on the same order-3 dictionary (`dictridge`) degrades far more
  gracefully (0.946). Remedy tested: promotion with backfill (`lace_p`) recovers 1.000 after the first sleep; the
  order-4 dictionary (`lace4`) gives the same curve at 6× the statistics.
* **F2 — perceptual / high-entropy inputs.** Conjunctions of raw pixels or tokens are useless; LACE needs a
  variable-level schema. It inherits all weaknesses of whatever frozen encoder provides the variables.
* **F3 — candidate explosion.** G = C(V,≤k): V=100, k=3 gives ≈1.7·10⁵ groups per output, so the per-sample fast
  path becomes expensive. Remedies (untested): candidate sets proposed by pairwise statistics, count-min sketches
  for unpromoted groups (approximate evidence with an ε‖N‖₁ error bound), hashing of cells into fixed tables (bounded
  memory; aliasing error that is order-invariant).
* **F4 — continuous variables.** Fixed quantisation limits resolution; generalisation is only via coarser levels;
  no extrapolation beyond visited cells. Smooth global regularities (e.g. linear dynamics) are learned cell by cell,
  i.e. far less sample-efficiently than by a parametric smooth model.
* **F5 — contradictory evidence and drift.** Abrupt regime changes are handled by forking (Exp B), but
  (a) gradual drift has no natural block boundary and produces either lag or a chain of forks; (b) forks are per
  output and start empty, so cells that did *not* change must be re-learned in the new context (a hierarchical prior
  from the parent context would fix this — untested); (c) spurious forks from noise bursts are possible (observed: 4
  spurious single-block assignments in 14,400 decisions, §6.3) and contexts grow without bound unless merged (merging is exact addition, but the
  merge decision is a model-selection problem).
* **F6 — unseen cells.** A cell never visited is predicted by the prior; LACE generalises only to configurations
  whose relevant sub-configurations were seen. Lower-order groups provide fallback only insofar as the evidence keeps
  weight on them.
* **F7 — confounding.** If within all observed data two candidate parent sets are perfectly correlated, evidence
  cannot distinguish them and the MAP structure can be non-causal; it will be corrected retroactively (exactly) once
  de-correlating data arrives, but not before. Exp A's tasks decorrelate variables by design — a favourable case.
* **F8 — values and policies are not additive.** Bellman targets depend on the current value function, so values
  cannot be folded additively. LACE should store the *world model* (transitions, rewards, outcome verification) and
  compute values by planning; caching values requires invalidation.
* **F9 — uniform additive readouts are dense.** The jointly-additive variant (ridge over all groups, `dictridge`)
  needs an O(N²) Gram (25 M numbers here, 167× LACE) and is slower to generalise (Exp A), but is the more robust
  readout under misspecification (F1). A bounded compromise — additive ridge over the top-m groups per output with
  backfilled cross-statistics — is untested [HYP].
* **F10 — sleep cost grows with history.** Backfill reads the whole ledger: the prototype re-scored candidates at
  every sleep (7–8 M sample-reads per 100-task run, O(n²/period) overall). Caching each evaluated candidate's counts
  and updating them additively makes the cost O(n) per *distinct* candidate — still linear in history, so the
  number of candidates ever evaluated must stay small.

---

## 5. Falsifiable predictions and decisive experiments

Each prediction names the outcome that refutes it.

| id | prediction | refuted if | status |
|---|---|---|---|
| E1 | Bitwise order invariance, shard-merge equality, restart equality, exact retraction | any bit differs | **confirmed**, 3 seeds (§6.1) |
| E2 | Over 100 task shifts with in-dictionary mechanisms: mean forgetting ≤ 0.5 pp and worst-task forgetting ≤ 2 pp (directive §17 thresholds), measured against each task's best earlier accuracy | thresholds exceeded | **confirmed** in A (0.0/0.0); **violated** by order-3 LACE under misspecification (A2: 1.5/13.7 pp), restored by promotion (0.0/0.0) |
| E3 | Zero-shot accuracy on unseen task combinations ≥ joint-trained MLP and ≥ exact ridge on 4096 frozen random features (RanPAC/ACIL-style) at equal data | either baseline matches or beats LACE | **not refuted**: LACE ≥ both at all 13 checkpoints; large gap early (t=10: 0.981 vs 0.848 / 0.845), negligible at t=100 (1.000 vs 0.997 / 0.990) |
| E4 | Active model size constant in #tasks and ∝ #mechanisms; stored statistics saturate | active size grows with #tasks | **confirmed** (active = 81·d, flat in t); but candidate statistics grow ~d³ (F3) |
| E5 | Order-4 mechanisms with an order-3 dictionary: LACE falls clearly below MLP-joint; the order-4 dictionary (= exact promotion) recovers | LACE(k=3) matches MLP-joint (then the test was not decisive) or lace4 does not recover | **confirmed**: 0.669 vs 0.981; lace4 and lace_p 1.000 |
| E6 | Regime switch A→B→A→B without boundaries: fork recalls a recurring regime within one block (≥ 90% in the first 50 samples), decay/SGD need re-learning, static averaging fails; no collateral damage on unchanged mechanisms | fork's recurrence accuracy ≤ decay's, or unaffected outputs degrade | **confirmed** (0.973 vs 0.38/0.32; unaffected 1.000) |
| E7 | Hashing cells into a fixed table: errors are order-invariant (equal on early and late tasks), unlike an equally sized SGD network | early tasks suffer more | **confirmed** on random facts (Exp C, §6.4) |
| E8 | LACE world model + planner: positive forward transfer to unseen goals in a compositional gridworld, model size ∝ #mechanisms | no transfer vs. model-free replay baseline | [PLANNED] |
| E9 | CAM audit: fraction of CAM effect variables whose evidence-selected parent set has order ≤ 3 | low fraction ⇒ H1 false, LACE unsuitable as CAM's core | [PLANNED] |

---

## 6. Prototype and results

Code: `proto/world.py` (factored causal world), `proto/lace.py` (LACE, DictRidge), `proto/lace_promote.py` (sleep-phase
promotion with ledger backfill), `proto/lace_fork.py` (context forking), `proto/baselines.py` (MLP seq/replay/joint,
RF-ridge, kNN), `proto/exp_a.py`, `proto/exp_b.py`, `proto/exp_c.py`, `proto/check_exact.py`, `proto/summarize.py`.
Raw per-seed JSON in `proto/results/{a,a2,b,c,growth}/`, all tables in `proto/results/SUMMARY.md`, logs in
`proto/logs/`. Seeds 0, 1, 2 (seed 99 for the few tuning choices only; App. B.1). Everything is [EMP-ours] on toy
problems designed by the same team that proposes LACE — **independent re-runs and harder, externally designed
benchmarks are required before any of this counts as evidence about CAM** (README rule 7).

**World (Exp A/A2/B).** d = 10 ternary state variables and a ternary action; each next-state variable j is produced
by its own random mechanism table f_j over (2 parent variables, action) — order 3 (A) — or (3 parents, action) —
order 4 (A2); 10% label noise; evaluation against the noise-free mechanism. A *task* restricts every variable to a
random 2-of-3 subset of values (and the action to 2 of 3), so tasks cover different, overlapping regions; 100 tasks ×
100 training samples, 200 test samples per task, 30 held-out tasks that are unseen subset combinations. 94.7% of
held-out test inputs are full joint configurations that never occur in training, so held-out accuracy measures
compositional generalisation, not recall. Per-task accuracy R[t,i] at t ∈ {1,2,5,10,20,…,100} plus R[i,i] after
every task (not for ridge baselines/MLP-joint, which are evaluated at checkpoints only; their forgetting is computed
over checkpoints).

### 6.1 Exactness, persistence, mergeability (E1) — `check_exact.py`, 3 seeds, 40 tasks each

| check | result (all 3 seeds) |
|---|---|
| statistics after in-order / reversed / shuffled task order | bitwise identical; prediction max-abs difference 0.0 |
| 4 shards learned in 4 separate OS processes, merged by addition | bitwise identical to sequential; max-abs 0.0 |
| save → reload in a fresh interpreter → predict | bitwise identical (state file ≈ 215 kB) |
| learn a task then subtract it (abelian-group retraction) | bitwise identical to the state before |
| DictRidge incremental (A, B) vs one batch | bitwise identical |
| ridge over instantiated features only vs over the full 4,984-feature dictionary (Thm 3) | max-abs weight difference ≤ 3.7·10⁻¹⁵; weights on never-activated features exactly 0.0 |
| contrast: the same MLP trained on the same 40 tasks in forward vs reverse order | predictions disagree on 23.1 / 24.0 / 24.0 % of query outputs |

### 6.2 Compositional stream (E2–E5)

Key numbers (mean over 3 seeds; full tables with standard deviations, worst-task accuracy, BWT, R[i,i] and all
checkpoints in Appendix C). Forgetting = best earlier accuracy on task i (incl. R[i,i] where measured) minus final
accuracy, in percentage points; stored numbers include the ledger for lace_p and all stored data for mlp_joint.

| method | A: held-out @5 / @10 / @100 tasks | A: final seen acc | A: forgetting mean / max (pp) | A2: held-out @10 / @100 | A2: forgetting mean / max (pp) | stored numbers (A) |
|---|---|---|---|---|---|---|
| lace | 0.889 / 0.981 / 1.000 | 1.000 | 0.0 / 0.0 | 0.622 / 0.669 | 1.5 / 13.7 | 149,520 |
| lace_p | 0.889 / 0.981 / 1.000 | 1.000 | 0.0 / 0.0 | 0.927 / 1.000 | 0.0 / 0.0 | 359,520 |
| lace4 | – | – | – | 0.927 / 1.000 | 0.0 / 0.0 | 951,420 (A2) |
| dictridge | 0.771 / 0.874 / 1.000 | 1.000 | -0.0 / 0.0 | 0.674 / 0.946 | -0.3 / 0.7 | 24,989,776 |
| rfridge | 0.749 / 0.845 / 0.990 | 0.994 | -0.1 / 0.3 | 0.628 / 0.875 | -0.4 / 0.8 | 17,039,360 |
| mlp_joint | 0.696 / 0.848 / 0.997 | 0.998 | 0.0 / 0.4 | 0.626 / 0.981 | -0.1 / 1.2 | 292,206 |
| mlp_replay | 0.707 / 0.834 / 0.957 | 0.959 | 0.7 / 3.1 | 0.630 / 0.890 | 0.5 / 3.8 | 103,206 |
| mlp_seq | 0.603 / 0.665 / 0.909 | 0.914 | 3.4 / 8.6 | 0.514 / 0.792 | 4.5 / 12.3 | 82,206 |
| knn | 0.624 / 0.683 / 0.870 | 0.888 | -0.0 / 2.0 | 0.570 / 0.781 | -0.2 / 2.5 | 210,000 |

Reading. (i) **Retention:** the additive learners (lace, lace_p, dictridge, rfridge) show no forgetting at the
directive's thresholds; mlp_seq forgets 3.4 pp on average (8.6 pp worst) and replay (10% reservoir) 0.7 / 3.1 pp.
(ii) **Transfer:** every method eventually generalises to unseen combinations in this matched world (mlp_joint
0.997, rfridge 0.990, dictridge 1.000 at t = 100); LACE's advantage is *sample efficiency of compositional transfer*
(t = 5: 0.889 vs 0.771 dictridge, 0.749 rfridge, 0.696 mlp_joint, 0.707 replay) at 1/167 of the ridge memory and
without storing data (mlp_joint must keep all 210 k data integers). (iii) **Structure:** the evidence picks the true
parent set for 97% of outputs after one task and 100% after two, and never revises it afterwards. (iv) **Growth
(table below):** the active model is exactly 81·d numbers (27 cells × 3 values per mechanism) at t = 10, 50 and 100
— proportional to mechanisms, flat in tasks; the stored candidate statistics saturate in t but grow ~d³ (20.8 k →
150 k → 558 k for d = 6 → 10 → 14), which is the F3 scaling cost. Lazy instantiation saves nothing here because the
dictionary is small and every cell gets visited; its value is for large or continuous schemas (untested).

*Growth: LACE state vs number of mechanisms (d) and tasks (t = 10 / 50 / 100)*

| d (= #mechanisms) | seeds | active params | instantiated cells | stored counts (lazy) | dense pre-allocated counts | held-out acc @100 |
|---|---|---|---|---|---|---|
| 6 | 3 | 486 / 486 / 486 | 1125 / 1156 / 1156 | 20,250 / 20,808 / 20,808 | 20,808 | 1.000 |
| 10 | 3 | 810 / 810 / 810 | 4854 / 4984 / 4984 | 145,630 / 149,520 / 149,520 | 149,520 | 1.000 |
| 14 | 3 | 1134 / 1134 / 1134 | 12868 / 13276 / 13276 | 540,442 / 557,592 / 557,592 | 557,592 | 1.000 |

**A2 (order-4 mechanisms, dictionary order 3) — the designed failure.** (A2 columns of the table above; full tables in Appendix C.)

Plain LACE plateaus at 0.669 and its *measured* forgetting violates the directive thresholds (1.5 pp mean, 13.7 pp
worst) even though it is exactly joint-equivalent: under misspecification the joint posterior itself oscillates
between approximating groups (F1). The additive readout over the same dictionary (dictridge) is much more robust
(0.946); mlp_joint (0.981) beats both, while RF ridge (0.875), replay (0.890) and kNN (0.781) also beat plain
LACE. One greedy promotion step with ledger backfill (`lace_p`) fires at the first sleep (t = 5) for every output
(10 promotions, 100% structure recovery) and reaches 1.000 by t = 30 with positive backward transfer (+1.0 pp: old tasks improve after promotion) — the same curve as the order-4 dictionary
(`lace4`) at 1/6 of its statistics, but with a 210 k-integer ledger and ≈ 7.4 M sample-reads of backfill work. In the
order-3 world (Exp A) the same promotion logic made **zero** promotions (Occam margin held) at a scoring cost of
8.4 M sample-reads.

### 6.3 Changing mechanisms, contradiction and recurrence (E6) — no task boundaries

d = 6; mechanisms of variables 0 and 1 switch A→B at task 30, back to A at task 50, to B at task 70 (B differs from A
on every cell, i.e. pure contradiction); each task is also a new region (novelty). Prequential accuracy (predict, then
learn) against the current regime.

| method | seeds | A0 aff | B30 aff | A50 aff | B70 aff | B30 unaff | A50 unaff | first 50 after B@30 | first 50 after A@50 | first 50 after B@70 | contexts per output |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fork | 3 | 0.990 ± 0.001 | 0.964 ± 0.001 | 0.995 ± 0.001 | 0.989 ± 0.005 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.677 ± 0.025 | 0.973 ± 0.012 | 0.973 ± 0.012 | [2, 2, 1, 1, 1, 1]; [3, 2, 1, 1, 1, 1]; [3, 2, 1, 1, 1, 2] |
| decay | 3 | 0.991 ± 0.001 | 0.953 ± 0.003 | 0.950 ± 0.002 | 0.896 ± 0.011 | 0.999 ± 0.000 | 0.998 ± 0.001 | 0.420 ± 0.171 | 0.377 ± 0.188 | 0.317 ± 0.153 | [1, 1, 1, 1, 1, 1]; [1, 1, 1, 1, 1, 1]; [1, 1, 1, 1, 1, 1] |
| static | 3 | 0.991 ± 0.001 | 0.069 ± 0.017 | 0.933 ± 0.012 | 0.050 ± 0.008 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.900 ± 0.087 | 0.023 ± 0.040 | [1, 1, 1, 1, 1, 1]; [1, 1, 1, 1, 1, 1]; [1, 1, 1, 1, 1, 1] |
| mlp_replay | 3 | 0.890 ± 0.015 | 0.689 ± 0.019 | 0.812 ± 0.014 | 0.691 ± 0.018 | 0.922 ± 0.003 | 0.923 ± 0.005 | 0.417 ± 0.025 | 0.643 ± 0.110 | 0.430 ± 0.056 | -; -; - |
| mlp_seq | 3 | 0.809 ± 0.022 | 0.780 ± 0.020 | 0.793 ± 0.030 | 0.732 ± 0.027 | 0.853 ± 0.014 | 0.873 ± 0.004 | 0.513 ± 0.067 | 0.403 ± 0.021 | 0.333 ± 0.112 | -; -; - |

The fork variant detects every one of the 18 regime switches (3 seeds × 2 affected outputs × 3 switches) in the
**first** block of 10 samples after the switch, recalls a recurring regime at 97% in its first 50 samples (decay:
32–38%, which must re-learn; static averaging: fails on B entirely), and leaves unaffected mechanisms at
accuracy 1.000. Errors: 4 spurious single-block assignments out of 14,400 output-block decisions (one on an unaffected
output; one opened a context that was later reused for regime B); the first exposure to B still has to be learned
from scratch (0.677 in the first 50 samples). The online MLP baselines are weak here (they never exceed 0.89 even in the stationary
phase; we did not tune them) — the decisive comparison is among the three LACE variants, which share everything but
the contradiction rule.

### 6.4 Incompressible random facts under an equal memory budget (E7, directive Stage 1)

*Experiment C: 10000 incompressible random facts, equal budget of 40,960 stored numbers (MLP hidden=952; replay buffer of 1000 facts is extra)*

| learner | mean recall | first 10 tasks | last 10 tasks | order-invariant |
|---|---|---|---|---|
| hashmem | 0.476 ± 0.003 | 0.468 ± 0.006 | 0.478 ± 0.004 | True |
| mlp_seq | 0.186 ± 0.003 | 0.117 ± 0.010 | 0.359 ± 0.011 | - |
| mlp_replay | 0.306 ± 0.004 | 0.257 ± 0.005 | 0.477 ± 0.015 | - |

With 10,000 random (key → label) facts and 40,960 stored numbers, every learner must lose information (Thm 6). The
additive hashed memory loses it **uniformly in time** (first-10-task recall 0.468, last-10 0.478; reversed order gives
identical per-task results), the equal-size MLP loses it by **recency** (0.117 vs 0.359), and replay (with an extra
buffer) reduces but does not remove the gradient (0.257 vs 0.477). The additive memory also stores 1.6–2.6× more facts.

### 6.5 What the prototype does not show

Nothing here involves CAM data, continuous variables, perception, planning, rewards, delayed outcomes, or more than
15 variables; the worlds were built by the proposing team and match LACE's inductive bias except where deliberately
broken (A2). The MLP baselines are small and lightly tuned; no EWC/GEM/GPM/CLEAR/DER baselines were run. Exp B's MLPs
are untuned online learners. All claims about scale (F3, F10), drift (F5), derived variables (2.5) and planning (E8)
remain [HYP]/[PLANNED].


---

## 7. Recommendation for Round 2

1. **Adopt the substrate, independent of the model.** Whatever architecture wins, its persistent knowledge should be
   (a) an append-only ledger and (b) a commutative, integer-exact fold of that ledger into sufficient statistics,
   with every other model (dense networks included) treated as a *cache* that can be recomputed or re-distilled from
   them. This makes order invariance, restart persistence, multi-process merge, rollback and exact unlearning
   automatic (E1) and turns "forgetting" into a property of the joint model that can be measured separately.
2. **Test LACE as CAM's world-model core** (transition / effect / reward / outcome-verification predictors over
   CAM's symbolic state and action variables) against Architecture A (exact ridge on frozen features), replay, and
   joint training on the lab's shared benchmark ladder (stages 2–6), with an *independent* team designing the worlds.
   First run E9 (does CAM's data have low-order mechanisms?) — if not, LACE should not be CAM's core.
3. **Highest-value open problems** for Round 2: (i) a bounded readout that is as sample-efficient as single-group BMA
   when the structure is right and as graceful as additive ridge when it is wrong (top-m additive layer, F1/F9);
   (ii) candidate generation without O(V^k) statistics (F3: sketches, hashing, pairwise screening) and promotion cost
   (F10: candidate caching); (iii) forks that inherit unchanged cells from their parent context, and drift (F5);
   (iv) a planner over LACE (E8) — values are not additive (F8).
4. **Cross-examination requests.** To architecture teams proposing gradient-trained growing representations: show a
   retention invariant that survives an encoder update without a ledger backfill, or concede that one is needed. To
   the theory team: check or refute A.2(c) (multi-group additive readouts need order-2k cross statistics) and the
   heuristic fork-delay bound A.6. To evaluators: re-run E1–E7 from `proto/` with different seeds and break the worlds
   (correlated inputs within tasks, partial-cell regime changes, continuous variables).
5. **Disagreement with DIRECTIVE §9 as phrased.** A growing *learned* feature map with analytic readout is the
   hardest place to obtain exactness (PKD, missing cross-covariances). We recommend data-independent dictionaries plus
   evidence-based selection and backfilled promotion instead, and keeping gradient training out of the retention path.

---

## Appendix A — proofs

Notation: a stream z_1..z_n, z = (x, y); x = (x_1..x_V) with finite cardinalities; for S ⊆ [V], c_S(x) is the joint
value of x_S ("cell"). A *group* is S; the dictionary 𝒟 = {(S,c) : |S| ≤ k}.

**A.1 Theorem 1 (additive learners).** Let (Σ,⊕,0) be a commutative monoid, s : 𝒵 → Σ, σ(z_1..z_n) =
s(z_1) ⊕ … ⊕ s(z_n), and let the predictor be f = Pred(σ). Then (i) σ is invariant under every permutation of the
stream; (ii) for every partition of the stream into shards P_1..P_m, ⊕_r σ(P_r) = σ; (iii) if Σ is a group,
σ ⊖ s(z_i) = σ(stream without z_i). *Proof.* (i)–(ii) by associativity and commutativity; (iii) by existence of
inverses. ∎ *Corollary.* Let J_t(i) be the performance on task i of Pred applied to the state computed in one batch
from all data of tasks 1..t. Then for any task order the continual learner has R[t,i] = J_t(i); forgetting relative
to joint training is identically 0. Any decrease of R[t,i] over t is a property of the *joint* model (capacity
aliasing, or a justified revision), never of the order. *Numerical note.* Floating-point ⊕ is not associative, so
bitwise (i)–(iii) need exact arithmetic; integer counts (or integer Gram entries of 0/1 features below 2^53) give it.

**A.2 Theorem 2 (what bounded exact additive memory can represent).** (a) [THM-src: Darmois 1935 / Koopman 1936 /
Pitman 1936; Koopman, Trans. AMS 1936] For i.i.d. samples from a family with parameter-independent support and
regularity conditions, a sufficient statistic of fixed dimension for all sample sizes exists only if the family is an
exponential family. (b) [THM-ours] For the conditional probability table family on parent set S,
p(y_j = v | x) = θ_{S, c_S(x), v}, the likelihood is Π_c Π_v θ_{c,v}^{N[S,c,v]}, so by the factorisation theorem the
table N[S,·,·] is sufficient, and under a Dirichlet prior the evidence and the posterior predictive are functions of
it. For the Bayesian model average over S ∈ 𝒮 the union of the tables is sufficient. (c) [THM-ours] For a model
that *adds* contributions of two groups S, S' (additive logits, or Gaussian ridge on both groups' indicators), the
log-partition term (resp. the Gram matrix) depends on the co-occurrence counts of (c_S(x), c_{S'}(x)), i.e. on
x-marginals of order up to |S ∪ S'| ≤ 2k, which the per-group tables do not contain. *Consequence:* the per-group
BMA is a family over 𝒟 whose exact sufficient statistic has size O(#cells · K) per output (we do not claim it is the
largest such family); additive
multi-group readouts need an O(N²) cross-statistic (DictRidge's Gram). The transfer of (a) from i.i.d. families to
conditional models with arbitrary designs is not claimed ([HYP]); (b) and (c) are direct.

**A.3 Theorem 3 (lazy instantiation is exact).** Let {φ_k} be a fixed dictionary (finite or countable, each input
activating finitely many features) and 𝒜 = {k : ∃ i ≤ n, φ_k(x_i) ≠ 0}. (a) Ridge: J(w) = ‖y − Φw‖² + λ‖w‖² with
λ > 0 has the unique minimiser w_{𝒜ᶜ} = 0, w_𝒜 = (Φ_𝒜ᵀΦ_𝒜 + λI)⁻¹Φ_𝒜ᵀy. *Proof.* Columns of Φ outside 𝒜 are
zero, so J(w) = ‖y − Φ_𝒜w_𝒜‖² + λ‖w_𝒜‖² + λ‖w_{𝒜ᶜ}‖², which separates; the second block is minimised at 0 and the
first is a finite strictly convex ridge problem (the countable case is the same argument in ℓ²). ∎ (b) Dirichlet
cells: an unvisited cell contributes the factor Γ(Kβ)/Γ(Kβ) · Π_v Γ(β)/Γ(β) = 1 to the evidence and its predictive
is the prior; so allocating a cell at first visit with zero counts reproduces the fully pre-allocated model exactly.
(c) Converse: if a feature ψ added at time t had ψ(x_i) ≠ 0 for some i < t, zero-padding sets (ΦᵀΦ)_{ψψ} to the
post-t sum instead of the full sum, and the solution differs from joint ridge whenever those historical terms are
not themselves zero-weighted — so **zero-padding is exact iff the new feature vanished on all past inputs.** A fixed
dictionary instantiated on first activation satisfies this by construction. ∎

**A.4 Theorem 4 (retroactive structure learning).** With L_S = log Π_c [Γ(Kβ)/Γ(Kβ + N_c) Π_v Γ(β + N_cv)/Γ(β)],
the chain rule gives L_S = Σ_t log p(y_t | x_t, z_{<t}, S) for *any* order of the stream (each term depends on the
order, the sum does not). Hence the incremental update L_S += log p(y_t | ·) equals the batch evidence exactly and the
structure posterior w_S ∝ π(S) e^{L_S} is a function of the current statistics only: a change of MAP structure
re-reads all past evidence, it does not overwrite anything. ∎

**A.5 Proposition 4 (locality of interference).** p(·|x) = Σ_S w_S p_S(·|c_S(x)). After adding data,
p' − p = Σ_S (w'_S − w_S) p'_S + Σ_S w_S (p'_S − p_S), so ‖p' − p‖₁ ≤ 2·TV(w', w) + Σ_S w_S ‖p'_S − p_S‖₁, and
p'_S(·|c_S(x)) = p_S(·|c_S(x)) unless the new data contain an input with the same cell c_S(x). With a fixed
structure (w a point mass) predictions at x are **bitwise** unchanged by any data that do not share x's mechanism
cell. ∎ The only non-local channel is the structure posterior, which is itself exact joint inference (Thm 4).

**A.6 Proposition 5 (fork delay; heuristic).** A block M is committed to a fresh context instead of the current
context κ (with n_κ committed blocks) iff log p(M | fresh) − log p(M | κ) > log(n_κ/α). Each sample in a visited,
contradicted cell contributes, in expectation over the new outcome distribution q, δ = E_q[log u(y)] −
E_q[log p_κ(y)] where u is the fresh model's predictive (≈ uniform, log u ≈ −log K); for a confident wrong p_κ,
δ ≈ CE(q,p_κ) − log K > 0, so a fork occurs after ≈ log(n_κ/α)/δ contradicting samples (≈ 3 in Exp B's setting:
n_κ ≈ 300 blocks, α = 1, δ ≈ 1.9 nats). A sample in an unvisited cell has δ ≈ 0 (both predictives ≈ prior), so
novelty alone does not fork. When a previously forked regime returns, its context assigns high likelihood and wins
within a block. This is an expectation argument, not a high-probability bound [THM-ours, heuristic].

**A.7 Theorem 6 (fixed-size perfect continual learning is impossible for incompressible streams).** Let b_1..b_n be
i.i.d. uniform bits attached to n distinct keys, and let the learner's state after the stream be a random variable Z
taking at most 2^B values. For any decoder with per-bit error P_i, Fano gives 1 − h(P_i) ≤ I(b_i; Z); since the b_i
are independent, Σ_i I(b_i; Z) ≤ I(b_1..b_n; Z) ≤ B. By concavity of h, with P̄ = mean P_i: n(1 − h(P̄)) ≤ B, i.e.
P̄ ≥ h⁻¹(1 − B/n). Zero average error requires B ≥ n. ∎ For LACE (bounded dictionary) this means: a stream with more
incompressible content than the dictionary can hold is necessarily aliased — symmetrically in time
(Thm 1), never by recency.

## Appendix B — reproduction and references

### B.1 Reproduction (all CPU, research lane; seeds 0,1,2; dev/tuning seed 99 only)

```
cd research/continual_learning/proposals/X2/proto
P="taskset -c 48-55,96-103 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /workspace/venvs/clr/bin/python"
for s in 0 1 2; do
  $P exp_a.py --seed $s --methods lace --out results/a                                   # LACE (diag eval every task)
  $P exp_a.py --seed $s --epochs 30 --threads 1 --methods mlp_seq,mlp_replay,mlp_joint,knn --out results/a
  $P exp_a.py --seed $s --diag 0 --lam_dict 30 --lam_rf 30 --methods dictridge,rfridge --out results/a   # 4 threads
  $P exp_a.py --seed $s --n_parents 3 --methods lace --out results/a2
  $P exp_a.py --seed $s --n_parents 3 --epochs 30 --threads 1 --methods lace4,mlp_joint,mlp_replay,mlp_seq,knn --out results/a2
  $P exp_a.py --seed $s --d 6  --methods lace --diag 0 --out results/growth/d6
  $P exp_a.py --seed $s --d 14 --methods lace --diag 0 --out results/growth/d14
  $P exp_b.py --seed $s --out results/b
  $P exp_c.py --seed $s
done
$P check_exact.py            # writes results/check_exact.json
$P summarize.py              # writes results/SUMMARY.md
```
Hyper-parameters: β = 0.5 (Dirichlet), top-8 groups in the BMA, W = 10, α = 1 (fork); ridge λ = 30 for both ridge
baselines (chosen from {0.1, 1, 10, 30, 100} on dev seed 99, 20 tasks, by final seen-task accuracy); MLP
33→256→256→30, Adam 1e-3, 30 epochs per task (chosen on seed 99 from {10, 30, 100}: 30 gave ≈0.9 just-learned
accuracy), batch 32 (+32 replayed for mlp_replay, reservoir of 1000 samples = 10% of the stream); mlp_joint
re-initialised and trained 30 epochs (batch 64) on all data at each checkpoint; kNN k = 7 (Hamming). Exp B MLPs:
online, lr 3e-3, 10 Adam steps per block of 10, replay reservoir 500. No tuning on the evaluation seeds.

### B.2 References

Bibliographic metadata (title, authors, year, venue) of every item below was checked against a fetched source by a
verification pass run for this proposal (arXiv / DOI / proceedings / Crossref pages); machine-readable entries in
`papers_X2.jsonl`. Content statements attributed to these works are limited to their central, well-known claims; we
did not re-read full texts in this round, so any detailed claim about them should be re-checked by the literature
teams.

- Albus, J. S. (1975). A new approach to manipulator control: the cerebellar model articulation controller (CMAC).
  *J. Dynamic Systems, Measurement, and Control* 97(3):220–227. doi:10.1115/1.3426922 [PR]
- Bricken, T., Pehlevan, C. (2021). Attention approximates sparse distributed memory. *NeurIPS 2021*. arXiv:2111.05498 [PR]
- Cooper, G. F., Herskovits, E. (1992). A Bayesian method for the induction of probabilistic networks from data.
  *Machine Learning* 9:309–347. doi:10.1007/BF00994110 [PR]
- Cormode, G., Muthukrishnan, S. (2005). An improved data stream summary: the count-min sketch and its applications.
  *J. Algorithms* 55(1):58–75. doi:10.1016/j.jalgor.2003.12.001 [PR]
- Driscoll, J. R., Sarnak, N., Sleator, D. D., Tarjan, R. E. (1989). Making data structures persistent. *JCSS*
  38(1):86–124. doi:10.1016/0022-0000(89)90034-2 [PR]
- Evron, I., Moroshko, E., Ward, R., Srebro, N., Soudry, D. (2022). How catastrophic can catastrophic forgetting be in
  linear regression? *COLT 2022*, PMLR 178:4028–4079 [PR]
- Gardner, E. (1988). The space of interactions in neural network models. *J. Phys. A* 21(1):257–270 [PR]
- Gershman, S. J., Blei, D. M., Niv, Y. (2010). Context, learning, and extinction. *Psychological Review*
  117(1):197–209. doi:10.1037/a0017808 [PR] (latent-cause account of renewal; spontaneous recovery is treated in later
  work, not cited here)
- Heckerman, D., Geiger, D., Chickering, D. M. (1995). Learning Bayesian networks: the combination of knowledge and
  statistical data. *Machine Learning* 20:197–243 [PR]
- Kanerva, P. (1988). *Sparse Distributed Memory*. MIT Press. [book; publisher page not fetched — partially verified]
- Kleyko, D., Rachkovskij, D. A., Osipov, E., Rahimi, A. (2022). A survey on hyperdimensional computing aka vector
  symbolic architectures, Part I: models and data transformations. *ACM Computing Surveys* 55(6):130.
  doi:10.1145/3538531 [PR]
- Knoblauch, J., Husain, H., Diethe, T. (2020). Optimal continual learning has perfect memory and is NP-hard.
  *ICML 2020*, PMLR 119:5327–5337 [PR]
- Koopman, B. O. (1936). On distributions admitting a sufficient statistic. *Trans. AMS* 39(3):399–409 [PR; the
  Pitman–Koopman–Darmois theorem, THM-src]
- Lou, Y., Caruana, R., Gehrke, J., Hooker, G. (2013). Accurate intelligible models with pairwise interactions.
  *KDD 2013* [PR]
- MacKay, D. J. C. (1992). Bayesian interpolation. *Neural Computation* 4(3):415–447 [PR]
- McCloskey, M., Cohen, N. J. (1989). Catastrophic interference in connectionist networks: the sequential learning
  problem. *Psychology of Learning and Motivation* 24:109–165 [PR]
- McDonnell, M. D., Gong, D., Parvaneh, A., et al. (2023). RanPAC: random projections and pre-trained models for
  continual learning. *NeurIPS 2023*. arXiv:2307.02251 [PR]
- Plate, T. A. (1995). Holographic reduced representations. *IEEE Trans. Neural Networks* 6(3):623–641 [PR]
- Platt, J. C. (1991). A resource-allocating network for function interpolation. *Neural Computation* 3(2):213–225 [PR]
- Rahimi, A., Recht, B. (2007). Random features for large-scale kernel machines. *NIPS 2007* [PR]
- Ramsauer, H., Schäfl, B., Lehner, J., et al. (2021). Hopfield networks is all you need. *ICLR 2021*.
  arXiv:2008.02217 [PR]
- Schlag, I., Irie, K., Schmidhuber, J. (2021). Linear transformers are secretly fast weight programmers. *ICML 2021*,
  PMLR 139:9355–9366 [PR]
- Shapiro, M., Preguiça, N., Baquero, C., Zawirski, M. (2011). Conflict-free replicated data types. *SSS 2011*, LNCS
  6976:386–400 [PR]
- Smolensky, P. (1990). Tensor product variable binding and the representation of symbolic structures in
  connectionist systems. *Artificial Intelligence* 46(1–2):159–216 [PR]
- Strehl, A. L., Diuk, C., Littman, M. L. (2007). Efficient structure learning in factored-state MDPs. *AAAI 2007*
  [PR] (closest RL precedent for count-based structure learning of factored transition models)
- Tipping, M. E. (2001). Sparse Bayesian learning and the relevance vector machine. *JMLR* 1:211–244 [PR]
- Weinberger, K., Dasgupta, A., Langford, J., Smola, A., Attenberg, J. (2009). Feature hashing for large scale
  multitask learning. *ICML 2009* [PR]
- Zhuang, H., Weng, Z., Wei, H., et al. (2022). ACIL: analytic class-incremental learning with absolute memorization
  and privacy protection. *NeurIPS 2022*. arXiv:2205.14922 [PR]

Not cited although named in the brief: Fahlman & Lebiere's cascade-correlation (NIPS 2, 1990) and Adams & MacKay's
Bayesian online changepoint detection (arXiv:0710.3742) were verified and are relevant precedents for, respectively,
frozen-unit constructive growth and run-length-based change detection (an alternative to our block-wise fork rule).

## Appendix C — full result tables (verbatim copy of `proto/results/SUMMARY.md`)

### Experiment A: compositional stream, mechanisms of order 3 (in the dictionary)

| method | seeds | final acc, seen tasks | worst seen task | held-out (unseen combos) | mean forgetting | max forgetting | BWT | just-learned acc R[i,i] | persistent state (numbers; mlp_joint incl. stored data) | time s |
|---|---|---|---|---|---|---|---|---|---|---|
| lace | 3 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 149,520 | 31 |
| lace_p | 3 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 149,520 | 48 |
| dictridge | 3 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | -0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a | 24,989,776 | 268 |
| rfridge | 3 | 0.994 ± 0.001 | 0.985 ± 0.003 | 0.990 ± 0.002 | -0.001 ± 0.000 | 0.003 ± 0.000 | n/a | n/a | 17,039,360 | 446 |
| mlp_joint | 3 | 0.998 ± 0.001 | 0.993 ± 0.004 | 0.997 ± 0.001 | 0.000 ± 0.000 | 0.004 ± 0.001 | n/a | n/a | 292,206 | 255 |
| mlp_replay | 3 | 0.959 ± 0.004 | 0.939 ± 0.004 | 0.957 ± 0.005 | 0.007 ± 0.001 | 0.031 ± 0.001 | 0.008 ± 0.002 | 0.951 ± 0.002 | 103,206 | 95 |
| mlp_seq | 3 | 0.914 ± 0.007 | 0.862 ± 0.015 | 0.909 ± 0.006 | 0.034 ± 0.007 | 0.086 ± 0.012 | -0.029 ± 0.008 | 0.943 ± 0.003 | 82,206 | 80 |
| knn | 3 | 0.888 ± 0.003 | 0.857 ± 0.002 | 0.870 ± 0.006 | -0.000 ± 0.002 | 0.020 ± 0.001 | 0.035 ± 0.002 | 0.853 ± 0.002 | 210,000 | 295 |

Held-out (unseen task combinations) accuracy vs number of training tasks (mean over seeds):

| method | 1 | 2 | 5 | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lace | 0.500 | 0.626 | 0.889 | 0.981 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| lace_p | 0.500 | 0.626 | 0.889 | 0.981 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| dictridge | 0.496 | 0.586 | 0.771 | 0.874 | 0.954 | 0.985 | 0.995 | 0.998 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| rfridge | 0.491 | 0.581 | 0.749 | 0.845 | 0.918 | 0.946 | 0.962 | 0.972 | 0.979 | 0.983 | 0.985 | 0.988 | 0.990 |
| mlp_joint | 0.462 | 0.518 | 0.696 | 0.848 | 0.950 | 0.981 | 0.990 | 0.994 | 0.994 | 0.996 | 0.997 | 0.997 | 0.997 |
| mlp_replay | 0.468 | 0.540 | 0.707 | 0.834 | 0.916 | 0.938 | 0.943 | 0.949 | 0.955 | 0.952 | 0.952 | 0.956 | 0.957 |
| mlp_seq | 0.468 | 0.511 | 0.603 | 0.665 | 0.796 | 0.830 | 0.848 | 0.866 | 0.882 | 0.894 | 0.887 | 0.899 | 0.909 |
| knn | 0.467 | 0.521 | 0.624 | 0.683 | 0.743 | 0.778 | 0.805 | 0.828 | 0.840 | 0.852 | 0.860 | 0.866 | 0.870 |

LACE structure recovery (fraction of outputs whose MAP group = true parents+action) and active parameters per checkpoint (seed mean):

| t | 1 | 2 | 5 | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| structure recovery | 0.97 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| active params | 786 | 810 | 810 | 810 | 810 | 810 | 810 | 810 | 810 | 810 | 810 | 810 | 810 |
| instantiated cells | 1563 | 2568 | 4257 | 4854 | 4982 | 4984 | 4984 | 4984 | 4984 | 4984 | 4984 | 4984 | 4984 |

lace_p (order-3 + promotion with exact ledger backfill every 5 tasks), final checkpoint, seed mean: structure recovery 1.00; promotions 0.0; statistics 149,520 ints + ledger 210,000 ints; samples re-read for backfill 8,400,000; active params 810
lace_p structure recovery at t=5/10/20: 1.00 / 1.00 / 1.00

Fraction of held-out test inputs whose full joint configuration never occurs in training: 0.947 ± 0.000

### Experiment A2: mechanisms of order 4 (NOT in the order-3 dictionary)

| method | seeds | final acc, seen tasks | worst seen task | held-out (unseen combos) | mean forgetting | max forgetting | BWT | just-learned acc R[i,i] | persistent state (numbers; mlp_joint incl. stored data) | time s |
|---|---|---|---|---|---|---|---|---|---|---|
| lace | 3 | 0.682 ± 0.003 | 0.602 ± 0.009 | 0.669 ± 0.006 | 0.015 ± 0.003 | 0.137 ± 0.028 | -0.007 ± 0.002 | 0.689 ± 0.003 | 149,520 | 54 |
| lace_p | 3 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.010 ± 0.001 | 0.990 ± 0.001 | 151,950 | 50 |
| lace4 | 3 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.001 ± 0.000 | 0.999 ± 0.000 | 951,420 | 85 |
| dictridge | 3 | 0.960 ± 0.003 | 0.926 ± 0.003 | 0.946 ± 0.001 | -0.003 ± 0.001 | 0.007 ± 0.002 | n/a | n/a | 24,989,776 | 249 |
| rfridge | 3 | 0.901 ± 0.003 | 0.859 ± 0.005 | 0.875 ± 0.001 | -0.004 ± 0.000 | 0.008 ± 0.002 | n/a | n/a | 17,039,360 | 395 |
| mlp_joint | 3 | 0.986 ± 0.002 | 0.972 ± 0.008 | 0.981 ± 0.003 | -0.001 ± 0.001 | 0.012 ± 0.007 | n/a | n/a | 292,206 | 239 |
| mlp_replay | 3 | 0.904 ± 0.008 | 0.867 ± 0.007 | 0.890 ± 0.009 | 0.005 ± 0.003 | 0.038 ± 0.009 | 0.028 ± 0.001 | 0.876 ± 0.007 | 103,206 | 153 |
| mlp_seq | 3 | 0.808 ± 0.018 | 0.749 ± 0.024 | 0.792 ± 0.017 | 0.045 ± 0.009 | 0.123 ± 0.008 | -0.037 ± 0.008 | 0.845 ± 0.009 | 82,206 | 104 |
| knn | 3 | 0.805 ± 0.002 | 0.762 ± 0.009 | 0.781 ± 0.003 | -0.002 ± 0.002 | 0.025 ± 0.005 | 0.045 ± 0.003 | 0.760 ± 0.004 | 210,000 | 260 |

Held-out (unseen task combinations) accuracy vs number of training tasks (mean over seeds):

| method | 1 | 2 | 5 | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lace | 0.420 | 0.478 | 0.586 | 0.622 | 0.647 | 0.657 | 0.664 | 0.666 | 0.669 | 0.669 | 0.669 | 0.673 | 0.669 |
| lace_p | 0.420 | 0.478 | 0.770 | 0.927 | 0.995 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| lace4 | 0.456 | 0.547 | 0.770 | 0.927 | 0.995 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| dictridge | 0.428 | 0.482 | 0.592 | 0.674 | 0.779 | 0.839 | 0.875 | 0.901 | 0.916 | 0.927 | 0.935 | 0.941 | 0.946 |
| rfridge | 0.417 | 0.462 | 0.559 | 0.628 | 0.716 | 0.763 | 0.794 | 0.818 | 0.835 | 0.848 | 0.858 | 0.867 | 0.875 |
| mlp_joint | 0.390 | 0.422 | 0.533 | 0.626 | 0.743 | 0.821 | 0.885 | 0.923 | 0.949 | 0.967 | 0.972 | 0.977 | 0.981 |
| mlp_replay | 0.393 | 0.438 | 0.544 | 0.630 | 0.724 | 0.776 | 0.809 | 0.837 | 0.853 | 0.865 | 0.876 | 0.886 | 0.890 |
| mlp_seq | 0.393 | 0.415 | 0.473 | 0.514 | 0.595 | 0.628 | 0.674 | 0.705 | 0.727 | 0.738 | 0.751 | 0.780 | 0.792 |
| knn | 0.405 | 0.443 | 0.517 | 0.570 | 0.629 | 0.669 | 0.696 | 0.723 | 0.740 | 0.755 | 0.764 | 0.774 | 0.781 |

LACE structure recovery (fraction of outputs whose MAP group = true parents+action) and active parameters per checkpoint (seed mean):

| t | 1 | 2 | 5 | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| structure recovery | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| active params | 810 | 810 | 810 | 810 | 810 | 810 | 810 | 810 | 810 | 810 | 810 | 810 | 810 |
| instantiated cells | 1563 | 2568 | 4257 | 4854 | 4982 | 4984 | 4984 | 4984 | 4984 | 4984 | 4984 | 4984 | 4984 |

lace_p (order-3 + promotion with exact ledger backfill every 5 tasks), final checkpoint, seed mean: structure recovery 1.00; promotions 10.0; statistics 151,950 ints + ledger 210,000 ints; samples re-read for backfill 7,355,000; active params 2,430
lace_p structure recovery at t=5/10/20: 1.00 / 1.00 / 1.00

Fraction of held-out test inputs whose full joint configuration never occurs in training: 0.947 ± 0.000

### Experiment B: changing mechanisms and recurrence (prequential accuracy)

| method | seeds | A0 aff | B30 aff | A50 aff | B70 aff | B30 unaff | A50 unaff | first 50 after B@30 | first 50 after A@50 | first 50 after B@70 | contexts per output |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fork | 3 | 0.990 ± 0.001 | 0.964 ± 0.001 | 0.995 ± 0.001 | 0.989 ± 0.005 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.677 ± 0.025 | 0.973 ± 0.012 | 0.973 ± 0.012 | [2, 2, 1, 1, 1, 1]; [3, 2, 1, 1, 1, 1]; [3, 2, 1, 1, 1, 2] |
| decay | 3 | 0.991 ± 0.001 | 0.953 ± 0.003 | 0.950 ± 0.002 | 0.896 ± 0.011 | 0.999 ± 0.000 | 0.998 ± 0.001 | 0.420 ± 0.171 | 0.377 ± 0.188 | 0.317 ± 0.153 | [1, 1, 1, 1, 1, 1]; [1, 1, 1, 1, 1, 1]; [1, 1, 1, 1, 1, 1] |
| static | 3 | 0.991 ± 0.001 | 0.069 ± 0.017 | 0.933 ± 0.012 | 0.050 ± 0.008 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.900 ± 0.087 | 0.023 ± 0.040 | [1, 1, 1, 1, 1, 1]; [1, 1, 1, 1, 1, 1]; [1, 1, 1, 1, 1, 1] |
| mlp_replay | 3 | 0.890 ± 0.015 | 0.689 ± 0.019 | 0.812 ± 0.014 | 0.691 ± 0.018 | 0.922 ± 0.003 | 0.923 ± 0.005 | 0.417 ± 0.025 | 0.643 ± 0.110 | 0.430 ± 0.056 | -; -; - |
| mlp_seq | 3 | 0.809 ± 0.022 | 0.780 ± 0.020 | 0.793 ± 0.030 | 0.732 ± 0.027 | 0.853 ± 0.014 | 0.873 ± 0.004 | 0.513 ± 0.067 | 0.403 ± 0.021 | 0.333 ± 0.112 | -; -; - |

### Growth: LACE state vs number of mechanisms (d) and tasks (t = 10 / 50 / 100)

| d (= #mechanisms) | seeds | active params | instantiated cells | stored counts (lazy) | dense pre-allocated counts | held-out acc @100 |
|---|---|---|---|---|---|---|
| 6 | 3 | 486 / 486 / 486 | 1125 / 1156 / 1156 | 20,250 / 20,808 / 20,808 | 20,808 | 1.000 |
| 10 | 3 | 810 / 810 / 810 | 4854 / 4984 / 4984 | 145,630 / 149,520 / 149,520 | 149,520 | 1.000 |
| 14 | 3 | 1134 / 1134 / 1134 | 12868 / 13276 / 13276 | 540,442 / 557,592 / 557,592 | 557,592 | 1.000 |

### Experiment C: 10000 incompressible random facts, equal budget of 40,960 stored numbers (MLP hidden=952; replay buffer of 1000 facts is extra)

| learner | mean recall | first 10 tasks | last 10 tasks | order-invariant |
|---|---|---|---|---|
| hashmem | 0.476 ± 0.003 | 0.468 ± 0.006 | 0.478 ± 0.004 | True |
| mlp_seq | 0.186 ± 0.003 | 0.117 ± 0.010 | 0.359 ± 0.011 | - |
| mlp_replay | 0.306 ± 0.004 | 0.257 ± 0.005 | 0.477 ± 0.015 | - |
