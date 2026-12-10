# PROPOSAL I2: compounding through clonal recombination and dependency-closed differentiation

Author: radical architect I2.

Vantage point: how immune repertoires, germinal centres, developing tissues and markets acquire competences
and keep them. The design was reasoned independently. The only lab file read was `AGENT_PREAMBLE.md`.

Status: discovery mode. Toy results are in `RESULTS.md` and are "supported (discovery)" at most.

---

## 0. What "compounding" must mean, operationally

A system compounds when the **marginal cost** of acquiring a new capability falls with its experience, while
**active computation per decision stays bounded** and earlier capabilities stay intact and *usable*. The cost can
be counted in samples, search, or description length.

Two numbers make this measurable:

- `s_raw(c)` is the description length of capability c in the system's *initial* vocabulary.
- `s_lib(c; t)` is its description length in the vocabulary the system holds at time t.

A compounding learner keeps `s_lib(c_t; t)` roughly constant along a stream whose `s_raw(c_t)` grows. Sample
complexity follows the description length that the learner can actually use: for an evidence-based learner,
K ≳ s/(1 − H(ε)) labelled examples.

A **frozen model with perfect memory** of the raw experience is stuck with the vocabulary Φ it was frozen with. Its
sample cost on c tracks `s_Φ(c)`, and this grows with depth whenever the stream keeps introducing structure that Φ
lacks.

The separation therefore exists **only** when the stream keeps introducing new structure *and* that structure is
reachable in short steps from what is already known. Both conditions are falsifiable, and §A.9 tests both.

---

## Architecture A: Clonal Recombination Library (CRL)

**In one line.** Capabilities are frozen units in an append-only DAG. New ones are formed only by *recombining*
existing units (the V(D)J analogy). They are admitted by *Bayesian evidence* (affinity = bits saved). Units are
never modified. A task's head pointer can be superseded. Inference evaluates only the dependency closure of what
is needed.

### A.1 Objects

**Pool.** At time τ the pool is U_τ = X ∪ L_τ.
- X = {x_1, …, x_n} are the primitive inputs.
- L_τ = (u_1, …, u_M) is the library, in creation order.

**Unit.** A unit is u = (π_u, T_u), with value v_u(x) = T_u(v_{π_u(1)}(x), …, v_{π_u(k)}(x)), k ≤ k_max.
- π_u ⊂ {pool members created before u}, so the library is a DAG with a fixed topological order.
- In the toy, T_u is a lookup table {0,1}^k → {0,1} with k ≤ 3.
- In general, T_u is a small parametric map with parameters θ_u (see A.8).

**Task head.** head(t) ∈ L ∪ {provisional hypothesis}.

**Open buffer.** O = {t : (X_t, y_t)} holds raw examples of *unresolved* tasks only.

**Fingerprint.** Each unit has fp(u) = v_u(Z), its values on a fixed probe set Z, used for de-duplication.

### A.2 The germinal-centre reaction (learning rule for task t)

Candidate receptors are recombinations of pool members. The structure classes are:

| class | form | count of structures, N_c(P) |
|---|---|---|
| f1 | T(u) | P |
| f2 | T(u, v) | C(P,2) |
| f3 | T(u, v, w) | C(P,3) |
| d2 | T(g(a, b), c) | 5·C(P,2)·P |

- P = |U_τ|.
- In d2, g is a NEW hidden helper drawn from {∧, ∧¬, ¬∧, NOR, XOR}; complements are absorbed by T.
- Further classes, such as k > 3 or deeper helpers, follow the same pattern with larger N_c.

**Affinity is code length.** For a hypothesis h = (class c, structure s, table T):

  L(h, D_t) = log2|C| + log2 N_c(P) + L(y_t | h(X_t))

The label code L(y | h) is one of two options:

- **det** (deterministic table plus one global noise rate):
  L = #non-empty cells + log2 C(K, E) + log2(K+1), where E = Σ_cells min(n0, n1).
- **kt** (an independent Bernoulli per cell, Jeffreys / Krichevsky-Trofimov):
  L = Σ_cells KT(n0, n1).

The structure term log2 N_c(P) is a **uniform prior over the current pool**. The library *is* the prior, so a
capability that is short in library coordinates is cheap. Every table is fitted in closed form by majority vote per
cell. All candidates of a class are scored at once with matrix products of the K×P feature matrix; that is why
exhaustive search is cheap at toy scale.

**Selection (limiting help).** Let h* = argmin_h L(h, D_t). It is accepted iff

  L(h*, D_t) + m < L_ref(t)

- L_ref(t) = L_null(t) for a new task.
- L_ref(t) = L(current head as an f1 hypothesis) for a task that is committed but still open.
- m is the false-discovery margin in bits; posterior odds ≥ 2^m.

### A.3 Commit, protection and the dependency closure (memory cells)

**Commit appends.** On acceptance, the helper (if any) and the head are appended to L as frozen units.

**De-duplication.** If fp(new) = fp(existing), the existing unit is reused (a secondary response).

**Protection.**
- **Protected unit:** every u ∈ L, forever.
- **Dependency closure:** cl(u) = u ∪ ⋃_{p∈π_u} cl(p).
- Because units are immutable and parents always precede children, cl(u) is immutable too. Any capability that
  was ever correct stays exactly as correct: retention is bitwise. Nothing can change it except:
  - a task's head pointer moving to a strictly better unit, which leaves the old unit in place for its
    dependents;
  - provisional, uncommitted hypotheses.

**Plasticity.** The capacity to learn is never consumed. New units are always new (stem-like). The pool only
grows, so the reachable hypothesis space only grows.

### A.4 Re-entry, surveillance and supersession (affinity maturation without mutation)

**After a commit.** Let err_t be the training error of head(t) on D_t.
- **High affinity** (err_t ≤ τ): the task is *closed* and its raw data are dropped. This resembles a terminal
  plasma cell.
- **Low affinity:** the task stays *open*, and the head is usable but its raw data are kept. These are memory
  cells that re-enter reactions.
- This mirrors the germinal-centre fate decision. High-affinity B cells become plasma cells. Lower-affinity cells
  preferentially enter the memory pool and can re-enter germinal centres (Phan 2006; Shinnakasu 2016; Viant 2020,
  via the literature reader).

**Re-reaction.** Whenever the library grows, open tasks re-react. A task can then be solved *retroactively* when a
later task supplies the missing part. This is backward transfer with zero interference.

**Revisiting a closed task with fresh data.** This is *surveillance*.
- If err > τ on the new data, the task re-opens.
- A better hypothesis can then supersede the head pointer. The old unit is never edited.
- CLONALG, by contrast, replaces a memory cell when a better one is found; CRL keeps both, because dependents
  may rely on the old one.

### A.5 Coalition commit (cooperative funding of sub-abilities)

A sub-ability that no single task can pay for can be paid for jointly. During consolidation ("sleep"), every
candidate helper h = g(a, b) is scored against all open tasks:

  gain_t(h) = [ L_ref(t) − min_c L(T(h, c), D_t) ]_+

The head is charged log2 C(P+1, 2), exactly as in the normal search. The **joint model**, made of h plus the heads
of all clients with gain_t > 0, is accepted iff

  Σ_t gain_t(h) − log2(5·C(P,2)) > m,   with at least 2 clients.

This is DreamCoder's cross-task compression done online. It is also a Hayek-style economy in which a sub-contractor
is created only when its clients' combined willingness to pay exceeds its cost. Unlike Hayek, units are never
bankrupted or deleted: an idle unit is *dormant*, not dead.

### A.6 Inference

For task t, evaluate cl(head(t)) only, memoised. The cost is |cl(head(t))| table lookups. It does not depend on
|L|, so the library can hold millions of dormant units at zero per-decision cost.

Task identity is assumed in A; Architecture B removes that assumption. Without task identity, A needs a
recogniser: either B.4's evidence routing or a fingerprint index.

### A.7 Complexity

**Search per reaction (toy, exhaustive).**
- f2: O(K P²). f3: O(K P³). d2: O(K·5P²·P).
- All are dominated by dense matmuls, under 1 s for P ≤ 100.

**At scale.** Exhaustive search is replaced by *screened recombination*. Parents are sampled from a learned
usage-and-recency prior and pre-screened by an affinity statistic: marginal or pairwise mutual information with
the open residuals, as in cascade-correlation's covariance score. This gives O(K·m^k) per reaction with
m ≪ P.

**Screening is the weak point.** XOR-type parents have *zero* marginal affinity, so screening misses exactly the
parity-like compositions. See the failure modes.

**Other costs.**
- Sleep: O(|O|·K·P³) in the toy.
- Storage: O(M·(k + 2^k)) for units, plus the open buffers.
- Inference: O(|cl|).

### A.8 Beyond boolean units

Nothing above needs lookup tables.

**Units.** A unit can be any small map with a closed-form or fast fit:
- a linear-threshold unit over k parents, fitted by logistic regression;
- a 2-layer net over k parent embeddings;
- a vector-symbolic operator, such as binding of parent hypervectors (Plate 1995; Kanerva 2009).

**Evidence.** For real-valued units, use the *prequential* code length L = Σ_i −log p(y_i | x_i, θ̂_{<i}). This is
natural in a stream and needs no held-out split. The parameter cost then enters automatically through the
learning curve.

**Representation learning.** In CRL this *is* the growth of L. Each committed unit is a new feature that every
later reaction can use.

### A.9 Failure modes

The first three were observed in the toy; see `RESULTS.md`.

1. **Error cascade.**
   - With small K, the evidence rule accepts a *partly* correct hypothesis because it compresses, then freezes
     it. Children built on it inherit its error, and level-5 accuracy degrades.
   - Re-entry only helps when new data arrive.
   - Strict admission (only units with err ≤ τ become reusable) trades pollution against missing building blocks.
2. **Curriculum gaps (SQ hardness).**
   - A concept whose parents are hidden, never presented, and more than one helper away is unreachable.
   - Parity-like intermediates have no marginal signal, so no affinity gradient can find them (statistical-query
     lower bounds; gradient-based learners fail likewise).
   - CRL compounds only along a stream that visits intermediate structure.
3. **Unit-class bias.** Dense concepts such as majority-of-7 are long in sparse-lookup coordinates. A random-feature
   ridge model beats CRL on them. Fix: add unit classes such as linear-threshold units; their cost is a larger N_c.
4. **Library bloat.** log2 P is charged on every structure, so spurious units make *all* future learning slightly
   more expensive. Fix: a usage-based prior (CRP-like, P(u) ∝ n_u + α) instead of a uniform one.
5. **Search cost.**
   - Exhaustive recombination is polynomial in P, with degree k+1.
   - Screening is required at scale and is blind to XOR structure.
6. **Order sensitivity.** Complex tasks that arrive before their parts stay open, which costs raw memory, until
   the parts arrive. If the parts never arrive, they stay open forever. OOPS makes the same observation: a bad
   order can cost more than solving the final task directly.
7. **Task identity.** It is assumed in A.
8. **Evidence starvation (observed).** At K=32 examples per task the gate almost never opens: about 5 units, 40/45
   tasks still open. The system silently degrades to *exactly* the frozen learner with memory (0.717 vs 0.721
   main-all).
   - Compounding needs per-step evidence above a threshold of roughly log2(#structures) + margin bits.
   - Remedies:
     - pool evidence across revisits, which works (§A.4);
     - pool it across tasks, via coalition (§A.5);
     - use a learned, sharper structure prior so that likely recombinations cost fewer bits.

### A.10 Toy evidence so far

From `RESULTS.md`: 5 worlds, final accuracy, all baselines given perfect raw memory.

**Compounding over the matched control.** crl_full beats crl_stopgrow (the same learner with its library frozen
after stage A, plus perfect raw memory of every later task):
- K=64: +0.15 at L4 and +0.06 at L5; main-all 0.869 vs 0.814.
- K=128: +0.20 at L4 and +0.20 at L5; main-all 0.947 vs 0.851.
- Complete curriculum, K=64: +0.20 at L5.
- K=32: zero (evidence starvation).

**Against conventional baselines.** The best is the frozen random-feature model with ridge, at 0.655 (K=64).
MLPs with full replay and offline joint training reach about 0.63-0.64. These baselines are weak on sparse boolean
concepts *at every level*, so the gap to them mostly reflects inductive bias, not compounding.

**Retention and reuse.**
- Committed abilities are retained bitwise.
- At K=128, 100% of committed L4/L5 heads reuse units created at least 10 tasks earlier.
- Each such head is one fan-in ≤ 3 unit in library coordinates, while its raw circuit spans about 16 units.

**Failures.**
- Error cascade: 82% of L5 tasks remain uncommitted at K=64.
- Hidden intermediates: only 12-23% are rediscovered.
- Dense concepts: RF-ridge 0.805 vs CRL 0.642.

### A.11 Decisive experiments (what would kill A)

- **E1, compounding.** Per-level accuracy and samples-to-criterion for:
  - full CRL;
  - CRL with the library disabled (search from raw inputs only, same search classes);
  - CRL whose library is frozen after stage A, with perfect raw memory of every later task.

  **Kill** if full CRL ≈ frozen-library CRL at depth ≥ 3.
- **E2, versus frozen model plus perfect memory.** Give every baseline all raw data:
  - k-NN;
  - frozen random-feature ridge;
  - an MLP trained on stage A, frozen, with logistic-regression or k-NN readout;
  - replay, fine-tune, fresh and joint MLPs.

  **Kill** if any frozen model plus retrieval matches CRL on tasks introduced after it was frozen.
- **E3, usable retention.** Bitwise retention is free. The real test is the fraction of later heads whose closure
  contains early units, and accuracy on early tasks at the end of the stream.
- **E4, scaling.** P from 10² to 10⁴ units with screened recombination: does the hit rate on depth-ℓ tasks hold
  as P grows? **Kill** if it collapses at P ~ 10³.
- **E5, non-symbolic.** A perceptual stream in which primitives must themselves be learned (Architecture B).
- **E6, curriculum ablations.** Fraction of hidden intermediates from 0 to 0.5, and scrambled order. Map where
  compounding stops.

---

## Architecture B: Germinal-Centre Network (GCN), a continuous, routed, developmental version of A

A is clean but symbolic. B keeps A's invariants and makes units differentiable:
- append-only;
- dependency-closed freezing;
- evidence-gated growth;
- coalition funding;
- closure-bounded inference.

B also removes the task-identity assumption.

### B.1 Objects

**Units.** v_u(x) = φ(W_u · v_{π_u}(x) + b_u) ∈ ℝ^{d_u}, with a sparse parent set |π_u| ≤ k. Primitive
"units" are frozen sensory encoders, or simply the raw input.

**Life-cycle state.** Each unit has s_u ∈ {progenitor, differentiated}.
- Progenitor units are plastic. Their learning rate follows a critical-period schedule
  η_u(a) = η_0·exp(−a/T_c), where a is the unit's age in updates.
- Differentiated units are frozen forever.

**Heads.** Each head is a sparse readout ŷ_h(x) = R_h · v_{S_h}(x) over a support S_h ⊂ U.

**Head keys.** Each head has a key κ_h ∈ {±1}^D, a hypervector summarising its context. It is a bundle of
role-filler bindings of input sketches and outcome statistics (Kanerva 2009).

### B.2 Learning and selection

**Recruitment (cascade-correlation with recombination).** A candidate pool C is formed by sampling parents from
the library with probability ∝ (usage_u + α)·|ρ(v_u, r)|, where r is the residual of the *open* heads.
Candidates are trained, with parents frozen, to maximise the summed covariance with all open residuals:

  S_c = Σ_{h∈open} Σ_o | Σ_i (v_c(x_i) − v̄_c)(r_{h,o,i} − r̄_{h,o}) |   (Fahlman & Lebiere 1990)

The sum over heads is the coalition mechanism of A.5 in differentiable form. A candidate is admitted iff it
lowers the summed *prequential* code length of the open heads by more than its description cost:
log2(parent choices) + ½·#params·log2 K.

**Differentiation rule (dependency-triggered).** A unit may change only while no differentiated unit and no
committed head depends on it. When head h commits, cl(h) differentiates. A head commits when its prequential
loss on the last W examples is within δ of its running minimum, or when its critical period ends. That freezing
is irreversible.

**The protected set** is exactly ⋃_{committed h} cl(h). Everything outside it is plastic and therefore cheap to
discard. Plastic units that are never adopted pay rent equal to their compute cost. When their balance is
negative they undergo apoptosis (deletion).

**Plasticity is preserved** by construction: new progenitors are always fresh, and nothing frozen is ever thawed.

### B.3 What is stored persistently

- Differentiated units (parameters and parents).
- Committed heads and their keys.
- A bounded reservoir of raw examples for *open* heads only.
- Usage counts.

### B.4 Inference without task identity: evidence routing

**Active head.** At step i, the active head is h* = argmax_h ℓ_h, a running log-evidence over the recent window W:

  ℓ_h(i) = λ·ℓ_h(i−1) + log p_h(y_i | x_i)

This is Bayesian model selection over the repertoire: the clone that recognises the antigen proliferates.

**Shortlist.** To bound compute, only the top-k heads by key similarity ⟨κ_h, enc(context_i)⟩ are scored. A
fresh head (a non-self response) is spawned when max_h ℓ_h falls below a novelty threshold relative to a
default model.

**Per-decision compute.** O(k_route · |cl(h)| + D) for the shortlist, plus the closures.

### B.5 Complexity

- **Training.** O(|C|·K·(fan-in)·#open heads) per recruitment round.
- **Storage.** Grows linearly with the number of committed units.
- **Inference.** O(|cl(active)|), independent of library size.

### B.6 Anticipated failure modes

1. Gradient-trained candidates inherit the SQ blindness to parity-like structure, even more than A's exhaustive
   tables.
2. Freezing too early freezes poor features. Freezing too late lets shared plastic units interfere across open
   heads; interference *is* allowed until commit.
3. Routing confusion when contexts share input distributions and differ only in the label rule. In that case the
   evidence router needs labels, or reward, before it can switch, so the first few decisions after a switch are
   wrong.
4. Key drift: none, because keys are frozen with heads, but stale keys accumulate. The fix is a shortlist index,
   not deletion.
5. Prequential MDL is expensive to compute exactly for nets; approximations such as online
   Laplace or block-prequential bring back tuning knobs.

### B.7 Decisive experiments

- **B-E1.** A perceptual compositional stream: concepts defined over the attributes of 2-4 digits or objects
  per image, with deeper levels composing earlier concepts.
  - Compare against a frozen pretrained encoder (CLIP ViT-B/32) with perfect raw-example memory and a k-NN or
    linear readout, plus replay fine-tuning of the same encoder.
  - **Kill** if frozen-CLIP + k-NN matches GCN on depth ≥ 3 concepts with equal labelled data.
- **B-E2.** Unknown task identity with recurring contexts. Measure switch latency and accuracy against an oracle
  that knows the task id.
- **B-E3.** Ablate dependency-triggered freezing, replacing it with freeze-on-age or never-freeze. Measure
  interference and forward transfer.

---

## 3. Borrowed mechanisms and why none of the sources already compounds

The primary sources were read through a literature sub-agent; see the citations at the end. Each row condenses
the eleven DIRECTIVE §6 questions as far as the source allowed.

| source | mechanism CRL/GCN borrows | retained | needs at inference | representation grows? | protected? | why it does not already compound |
|---|---|---|---|---|---|---|
| OOPS (Schmidhuber 2004) | append-only frozen code (`a_frozen`), callable by later programs; bias-optimal time sharing between extending the last solver and fresh search | frozen program tape | ordered tasks; runs the last solver | programs grow | yes, frozen code is non-writable | only the *latest* solver is extended; frozen fragments get harder to address as the tape grows (its Obs. 3.7); exact solutions only, so no noise; search is exponential in program length; needs a curriculum (Hanoi beyond 3 disks failed without 1ⁿ2ⁿ) |
| Hayek machine (Baum & Durdanovic 2000) | property rights and conservation of money for credit assignment; sub-contracting → A.5 coalition funding | wealthy agents | auction chain | agents evolve | **no**: idle or unprofitable agents are removed (Hayek4 removes agents idle for ~100 instances) | market pressure deletes rarely used skills, which is the opposite of retention; a single reward stream |
| CLONALG (de Castro & Von Zuben 2002) | affinity-proportional selection; memory cell replaced only by a better one; receptor editing (fresh random cells) → stem-like plasticity | one memory cell per antigen | affinity | no (fixed encoding) | partly | no composition; replacing the memory cell destroys the old one |
| Germinal centres (Victora et al. 2010; Gitlin 2014; Phan 2006; Shinnakasu 2016; Viant 2020) | limiting T-cell help ∝ antigen captured ∝ affinity → evidence threshold; high-affinity cells become plasma cells and low-affinity cells become memory cells that re-enter → A.4 close / open split | - | - | - | - | biology, not an algorithm |
| Cascade-correlation (Fahlman & Lebiere 1990) | candidate units maximise covariance with the residual; input weights frozen on install → B.2 | frozen hidden units | **all** units evaluated | yes | the output layer is retrained, so not fully | every unit is a new layer (depth grows linearly); no sparsity; no closure-bounded inference; no per-task heads |
| MNTDP (Veniat et al. 2021) | frozen modules plus a per-task path; zero forgetting; inference cost of one path | frozen modules | task id | sub-linear growth | yes | reuse is restricted to *one* earlier task's path prefix plus new modules; cannot reuse an arbitrary DAG of earlier abilities; input-side changes fall outside its search space |
| Mendez & Eaton 2021 | assimilation versus accommodation; keep a new component only if it pays (validation +5%) | per-task structures | task id; all components active | yes | via replay/EWC (components drift) | components keep changing; soft composition evaluates everything |
| DreamCoder (Ellis et al. 2021) | the library defines the prior (short in library ⇒ probable); compression across tasks → A.2 prior and A.5 coalition | growing library | examples | yes (symbolic) | additive | offline batch wake-sleep; noise-intolerant; very costly search (CPU-days to a CPU-year) |

**Synthesis.** Each source supplies one invariant and breaks another.

- OOPS and DreamCoder show that *a library used as a prior* makes deep problems shallow, which is the compounding
  effect itself (OOPS's ~1000× Hanoi speed-up; DreamCoder's 3.7% → 79.6% text editing). Both are batch-symbolic
  and noise-intolerant, and OOPS reuses only the latest solver.
- Hayek gives the right credit-assignment *accounting*, which is conservation and coalition payment. It pairs that
  with a deletion policy that destroys rare skills.
- Germinal centres separate the two fates cleanly: committed high-affinity effectors versus re-entering
  low-affinity memory. This is the missing piece for keeping *some* raw data without keeping all of it.
- MNTDP proves that frozen-module, per-path inference works at ResNet scale with zero forgetting. Its path prior is
  too narrow for compounding: one earlier task's prefix.

CRL combines them as:
- the DreamCoder prior, made online and noise-aware through exact Bayesian evidence;
- OOPS's append-only freezing, extended to *any* earlier unit through closure-bounded evaluation;
- Hayek-style coalition payment, without deletion of frozen units;
- the germinal-centre close/open split to bound raw memory.

**What none of them solves, and CRL does not either:** finding parity-like intermediates that the stream never
presents. That is a hardness barrier, not an engineering gap. A compounding system must either be *taught*
(curriculum), *explore* (spend search on unsupervised helpers, as in A.5), or be *told* (language or
demonstration).

---

## 4. Citations (as read by the literature sub-agent; unverified items flagged in its report)

- Schmidhuber, J. Optimal Ordered Problem Solver. *Machine Learning* 54:211–254, 2004. arXiv cs/0207097.
- Baum, E.B., Durdanovic, I. Evolution of cooperative problem solving in an artificial economy. *Neural
  Computation* 12(12):2743–2775, 2000.
  - Mechanism details via Kwee, Hutter & Schmidhuber, ICANN 2001 (arXiv cs/0105025).
  - Also Chang et al., ICML 2020 (arXiv 2007.02382).
- de Castro, L.N., Von Zuben, F.J. Learning and optimization using the clonal selection principle. *IEEE TEC*
  6(3):239–251, 2002. Details are partly from secondary sources and partly unverified.
- Fahlman, S.E., Lebiere, C. The Cascade-Correlation learning architecture. NIPS 2, 1990, with the author's
  `cascor1.cl` code.
- Veniat, T., Denoyer, L., Ranzato, M. Efficient continual learning with modular networks and task-driven priors.
  ICLR 2021 (arXiv 2012.12631).
- Mendez, J.A., Eaton, E. Lifelong learning of compositional structures. ICLR 2021 (arXiv 2007.07732).
- Ellis, K. et al. DreamCoder. PLDI 2021 (long version arXiv 2006.08381).
- Germinal centres:
  - Victora, G.D. et al. *Cell* 2010 (PMC3035939).
  - Viant, C. et al. *Cell* 2020 (PMC7722471).
  - Gitlin, Shulman & Nussenzweig, *Nature* 2014.
  - Phan et al., *J Exp Med* 2006.
  - Shinnakasu et al., *Nat Immunol* 2016.
  - Victora & Nussenzweig, *Annu Rev Immunol* 2012/2022 (abstracts only).
- Kanerva, P. Hyperdimensional computing. *Cognitive Computation* 1:139–159, 2009. Plate, T. Holographic reduced
  representations. *IEEE TNN* 1995. Both cited from background knowledge, not re-read.
- Krichevsky, R., Trofimov, V. The performance of universal encoding. *IEEE TIT* 1981 (KT estimator).
