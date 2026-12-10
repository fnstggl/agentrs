# PROPOSAL I1 — compounding as amortized compression

Team I1, radical architect. Vantage point: what an ideal lifelong learner must compute (Bayes / MDL, program
induction, library learning, causal abstraction), and which tractable architecture comes closest.
I reasoned independently: apart from `dni/AGENT_PREAMBLE.md`, I read none of the lab's earlier designs.
Toy evidence is in `RESULTS.md`; the code is `toy_libra.py`, `grids.py` and `rawmem_sim.py`.

---

## 0. What has to be computed (the argument the designs rest on)

**0.1 The ideal.** Write the stream as segments D_1, D_2, … (tasks or contexts; boundaries may be latent). The
ideal learner is a hierarchical Bayesian mixture:

    p(D_s | D_<s) = Σ_ℒ p(ℒ | D_<s) Σ_ρ p(ρ | ℒ) p(D_s | ρ)

Here ρ ranges over programs (computable hypotheses) and ℒ is a latent *library*: the shared structure that makes the
segments' programs short. The learner's lifetime loss is the prequential code length Σ_s −log2 p(D_s | D_<s)
(Dawid 1984; Rissanen 1978). Learning to learn is the posterior over ℒ.

**0.2 Compounding has an exact meaning.** Let K_t(ρ) = −log2 p(ρ | ℒ_t) be the code length, in bits, of a
solution under the learner's state at time t. Universal (Levin) search finds ρ in time about 2^{K_t(ρ)} · time(ρ)
(Levin 1973; Schmidhuber 2004). Compounding then means:

> At fixed per-decision compute T, the set of reachable solutions R_T(t) = {ρ : K_t(ρ) + log2 time(ρ) ≤ log2 T}
> grows over the lifetime. It grows because abstractions learned from earlier segments shorten the code of later,
> deeper ones.

A depth-d composition costs about d·ℓ₀ bits under the base primitives but about ℓ_new bits once its parts are
library entries. Each level of learned abstraction moves the reach by a whole level. The toy measures this.

**0.3 Learned structure can only win through computation.** By the data-processing inequality, a library ℒ_t
computed from D_<t holds no information that a perfect raw memory of D_<t lacks. So a learner can beat
"frozen model + perfect memory of raw experience" only when compute or memory is bounded. The learner pays for
search and compression once (offline, in "sleep") and reuses the result. The frozen system must re-derive the same
structure from raw data at every decision. This has three consequences:

1. The comparison is only meaningful at **matched per-decision compute**. With unbounded compute, the frozen system
   plus raw memory can simply re-run any learning algorithm inside its decision.
2. The learner's advantage should **grow with compositional depth**. Re-deriving a depth-d ability from raw data
   costs a search for every node of its dependency tree. Without an oracle telling the frozen system *which* past
   experiences are relevant, it costs a search over the whole memory.
3. Relevance retrieval *is* the learning problem. Choosing which past experiences matter is the library-induction
   problem in disguise.

**0.4 Two kinds of forgetting.** Making learned units immutable stops *destructive* forgetting. It does not stop
**accessibility forgetting**: an ability that still exists but now costs too many bits under the current prior to
be found within budget. With a count-based prior, the identification cost of an old entry grows only like
log2(lifetime). Every new unit, however, takes prior mass from the old ones. The toy shows that this second kind
can be severe: naive skill caching made *level-1 competence fall below the frozen model's*. A lifelong learner
therefore has to govern **what gets prior mass**, not only **what gets stored**. Retention guarantees of the
"mixing past posteriors" kind (Bousquet & Warmuth 2002) address the same issue: returning to a previously used
expert costs about log2 m bits for a pool of m, not log2 n.

**0.5 Storage versus computation.** Fragment grammars (O'Donnell 2015) and adaptor grammars (Johnson, Griffiths &
Goldwater 2007) treat "store this fragment as a unit or recompute it from parts?" as Bayesian inference over reuse.
This gives two storage channels with different evidence standards:

- **abstractions**, admitted only when they compress the past corpus (strict MDL test);
- **episodic programs** (cached solutions), stored freely but given prior mass only in proportion to *observed
  reuse*.

In the toy, each channel alone failed somewhere, and the combination was best (RESULTS.md).

**0.6 Causal abstraction.** A unit is only reusable if its interface is a stable intermediate variable that other
computations can consume. That is, it must be a causal abstraction (Geiger et al. 2021): intervening on the
intermediate value has the predicted downstream effect.

- In programs (architecture A), this holds by construction: the state between tokens is an explicit variable.
- In learned continuous units (architecture B), it has to be certified, using interchange interventions.

---

## 1. Architecture A — LIBRA (Lifelong Induction of a Bayesian Reusable-Abstraction library)

### 1.1 State (everything persistent)

| component | content | mutability |
|---|---|---|
| ℒ | library entries e = (type, body over earlier entries, frozen params θ_e, fingerprint, provenance) | append-only; each entry immutable |
| G | Dirichlet counts over token use (the library grammar), optionally contextual (parent/type) | counts only |
| 𝒞 | episodic program cache: solved programs with reuse counts | append-only, may be superseded |
| F | frontiers: for each solved segment, its k best programs (the compressed corpus) | append-only |
| M | raw memory of segments (for audit, re-compression and retries) | append-only |
| q_φ | amortized proposal (recognition model) p(ρ \| D) | fully plastic: it only orders search |
| Π | probe inputs drawn from the learner's own experience (for behavioural fingerprints) | fixed once drawn |

### 1.2 Model and objective

- **Programs.** Typed compositions of entries. In the toy these are pipelines; in general they are λ-terms over
  typed entries, with higher-order combinators as entries.
- **Prior.** A two-channel mixture per token position:

      P(tok) = (1 − λ) · P_DM(tok | counts_G)                         library channel (base + abstractions)
             +     λ  · (u_i + β) / Σ_j (u_j + β)   for cached program i       episodic channel
      λ | data ~ Beta(1 + #cache-token uses, 1 + #library-token uses)          (empirical Bayes: λ tracks reuse)

  Optionally there is a speed-prior factor 2^{−γ·log2 time(ρ)} (Schmidhuber's speed prior; Levin's Kt).
- **Likelihood.** p(D | ρ) under a noise model: exact match in the toy, ε-flip or Gaussian residual in general. For
  continuous leaves, add the parameter code ½·log2(n) bits per parameter, or use bits-back.
- **Library objective (two-part MDL, an approximation of the log evidence of ℒ):**

      J(ℒ) = L(ℒ) + Σ_s min_{ρ ∈ F_s} [ −log2 P(ρ | G_ℒ) − log2 p(D_s | ρ) ]
      L(ℒ) = Σ_{e ∈ ℒ} (|body_e| + 1) · log2(|ℒ| + 1)

  Here P(ρ | G_ℒ) is the Dirichlet-multinomial adaptive code of the token stream, with an END symbol per segment.
  The first occurrence of a new token pays its full surprise, and every added category dilutes the others, so the
  objective prices prior dilution automatically.

### 1.3 Learning rule (wake → sleep cycle)

1. **Wake (solve).** Run Levin / uniform-cost search over programs, in order of prior code length. Use
   observational-equivalence pruning: discard a partial program whose intermediate state was already reached more
   cheaply (Albarghouthi et al. 2013; Udupa et al. 2013). Interleave q_φ-guided and G-guided enumeration, so the
   worst case is at most twice as slow as without q. The compute budget is counted in *primitive applications*
   (a library token of inlined length k costs k), so abstractions never buy free compute. Store the frontier F_s
   (≤ 5 consistent programs within 4 bits of the best). If nothing is found, put D_s on a retry queue.
2. **Sleep A: refactor modulo observation.** Draw candidate fragments from contiguous token spans of all frontier
   programs. Identify two fragments when their *fingerprints* (their outputs on Π) are equal. This is a cheap,
   observational stand-in for babble's library learning modulo equational theories (Cao et al. 2023), and it lets
   commuting or otherwise rewritten variants count as reuse. Candidates must recur in ≥ 2 segments. Compute J
   exactly with a semantic segmentation DP (a span matches an entry iff their fingerprints are equal). Admit
   e* = argmin J(ℒ ∪ {e}) **iff** J(ℒ ∪ {e*}) < J(ℒ) − log2|C|. The log2|C| term (C = candidates scored) is a
   bits-denominated multiple-testing correction. Repeat up to a few times per sleep.
3. **Sleep B: cache.** Store each segment's MAP program in 𝒞 with reuse count 0. Reuses update u_i and λ. An
   admitted abstraction that is fingerprint-equal to a cached program supersedes it (the cached program is
   retired, not destroyed: it is still in F).
4. **Sleep C: amortize.** Train q_φ on (D_s, ρ_s) pairs and on "dreams" (programs sampled from G_ℒ and executed),
   as in DreamCoder (Ellis et al. 2021). q_φ can be retrained from scratch at any time from F and M, so its
   plasticity never threatens retention. *(Not implemented in the toy.)*
5. **Sleep D: retry.** Re-attempt queued failures with the new library. These solutions enter F offline.
6. **Grow a continuous leaf** (for non-symbolic data). Take the best partial program ρ_p (the prefix with the
   lowest residual code). Fit a parametric primitive g_θ on the residual problem, ρ = g_θ ∘ ρ_p, for example a
   small kernel machine or MLP from ρ_p's output type to the target type. Admit g_θ into ℒ (frozen) iff its
   parameter bits are paid for by residual code saved on held-out data, i.e. a prequential test. This is how new
   *representations* enter the system: features defined on top of old programs. This is HOUDINI's move (Valkov et
   al. 2018) with an MDL gate. *(Not implemented in the toy.)*
7. **Compile** (compute control). A hot entry whose inlined cost is high can be distilled into a cheaper equivalent
   (shorter program or direct module), verified on all stored segments that use it. The original stays as the
   reference definition, so semantics are never lost.

### 1.4 How new structure is created

There are four routes, each with its own evidence standard:

- abstraction (MDL, past compression);
- cache (free to store, prior mass proportional to observed reuse);
- continuous leaf (prequential residual MDL);
- compiled entry (verified equivalence).

Size is unbounded but governed by evidence. Active computation per decision is bounded separately by the search
budget T and the speed prior.

### 1.5 Protection and continued usability

- **Protected unit:** an entry e together with its dependency closure cl(e), i.e. every entry its body references,
  recursively. All of cl(e) is immutable, so every stored program in F re-executes bit-exactly forever.
- **What can change:** the counts in G, the reuse weights and λ, q_φ, retirement of a cached program in favour of
  an equivalent abstraction, and the append-only growth of ℒ, 𝒞, F and M.
- **Residual risk: accessibility.** For an entry with n_e uses among N tokens over T segments,

      −log2 P(e) = log2((N + T + α(|ℒ| + 1)) / (n_e + α)) = O(log N)

  So re-finding an m-token old ability costs Levin time O((cN)^m · time(ρ)): polynomial in lifetime, never
  exponential. The episodic channel keeps that constant small, because λ grows only when cached programs are
  actually reused. This is a testable prediction (decisive test D5).
- **Accessibility guard (program-level mixture with the frozen prior).** Search under
  P(ρ) = ½·P_ℒ(ρ) + ½·P_0(ρ), where P_0 is the birth prior over the primitives. In practice this means half the
  budget under the learned prior, then half under P_0. Every program then costs at most min(K_ℒ, K_0) + 1 bit, so
  the learner can never be more than a factor 2 in compute behind its *newborn self* on anything the newborn could
  do. This is the bits-level form of "never lose the ability to do what you could do at birth". It extends to every
  past prior state by mixing over checkpoints of G: the mixing-past-posteriors construction. A *per-token* mixture
  does not have this property. The toy shows that per-token cache mass dilutes base access (`libra_c` lost 0.21 L1
  solve rate on one seed). The guard (`libra_cg`) restores L1, but at fixed budget it **costs reach**: L3 0.62 vs
  0.78. The intended form is therefore *context-conditioned*: q_φ predicts which prior to spend budget on, keeping
  the ≤ 2× worst case by interleaving. That version is untested.
- **Plasticity:** fresh entries are always available. The base primitives keep a probability floor α/(N + …), and
  q is retrainable. There are no weights to saturate.

### 1.6 Inference (one decision)

1. Given context data D (a few examples), run search guided by q_φ and P. A recognised old ability is found after
   about 2^{K_t(ρ_old)} evaluations. In the toy, libra_c's retention probes needed a median of 31 / 36 / 96
   primitive applications at levels 1 / 2 / 3, versus 756 for the frozen searcher even at level 1.
2. Predict with the MAP program, or with a posterior mixture over the frontier when consistency is ambiguous.
3. Execution cost equals the inlined length of ρ (the speed prior keeps it bounded). Identification cost is ≤ T.

### 1.7 Complexity

- **Wake:** ≤ T primitive applications. In the toy T = 5·10⁴, which is about 0.05–0.3 s in Python.
- **Sleep A:** O(|C| · Σ_s |F_s| · ℓ · l_max) fingerprint lookups per admitted entry. Fingerprints are memoised per
  fragment. In the toy this is ≈ 0.3–1 s per sleep.
- **Memory:** O(|ℒ| + |𝒞| + |F| · ℓ) plus raw M. In the toy after 60 tasks: 5–10 abstractions, ≈ 30 cached programs.
- **Per-decision active compute:** O(T) worst case; O(inlined |ρ|) after identification.

### 1.8 Anticipated failure modes

The ones marked ✱ were observed in the toy.

1. ✱ **Syntactic variation hides reuse.** Commuting or rewritten forms of one concept do not share syntax.
   Syntactic refactoring under-admits (libra_syn < libra in RESULTS).
2. ✱ **Algebraic absorption of context ("nuisance").** When every instance of a concept is composed with something
   that partially cancels or absorbs it (e.g. `sym_h ∘ … ∘ flip_h`), the concept is **not a sub-span of any minimal
   program**, even semantically. Abstraction then stalls (p_noise = 1.0 stream). Fingerprinting does not fix this.
   It needs anti-unification over *equivalence classes* (e-graphs with the domain's equational theory, as babble
   does) or abstraction with holes. This is the toy's sharpest failure.
3. ✱ **Prior dilution / accessibility forgetting.** Naive OOPS-style caching of every solution, without
   reuse-weighting, made level-1 competence collapse below the frozen model (p_noise = 1.0).
4. ✱ **Curriculum dependence.** If the first level of structure is beyond base search reach, nothing bootstraps
   (no-curriculum stream).
5. **Spurious consistency** with few examples. Short wrong programs get admitted into F and pollute the corpus.
   Mitigation: frontier posterior weights, and re-validating F against M during sleep.
6. **False fingerprint equivalence.** Two different functions agree on Π, giving a corrupted refactoring.
   Mitigations: |Π| large and diverse, and verifying that every rewritten frontier program still fits its own
   segment.
7. **The search bottleneck remains.** Reach is ≈ 4–5 tokens at T = 5·10⁴. Compounding only helps if the world's
   new tasks are short *in the current library*.
8. **Hand-given primitives.** The toy's DSL is given. In perceptual domains, continuous leaves (1.3.6) carry the
   whole burden of representation learning and are untested here.
9. **Inference cost grows with abstraction depth** (inlined length), unless compiled (1.3.7).

### 1.9 Decisive experiments (each can kill A)

- **D1. Matched compute against frozen + perfect raw memory, as a function of depth.** Measure solve rate against
  per-decision compute for depth d = 1…5 compositions.
  - Kill if the frozen system plus raw memory, *with non-oracle retrieval*, matches LIBRA at equal compute for
    d ≥ 3.
  - Run the oracle-retrieval variant as an upper bound; LIBRA must win on compute, not necessarily on asymptotic
    solve rate.
- **D2. No-structure stream.** Kill if LIBRA is worse than frozen by more than noise; prior dilution would show up
  here.
- **D3. Partial-reuse / absorption stream.** Kill the claim of *abstraction* (as opposed to caching) if LIBRA ≤
  cache-only on streams where reuse is only partial.
- **D4. Generator ≠ learner DSL.** Generate tasks with a different primitive basis from the learner's, or use
  ARC-like human-made tasks. Kill if compounding (falling bits per task at fixed depth) disappears.
- **D5. Accessibility.** After N segments, re-present each old ability with k examples. Kill if the identification
  compute grows faster than polynomially in N, or if retention falls below 95 % for abilities solved once.
- **D6. Noise.** Add label noise ε. Kill if MDL with an ε-likelihood does not recover the noise-free library at
  ε ≤ 2 %.

---

## 2. Architecture B — EGG (Evidence-Gated Growth of a frozen feature DAG)

This is the connectionist face of the same principles. It handles perception at scale and gives up explicit control
flow.

### 2.1 Model

- **Nodes.** j = 1…J: h_j(x) = σ(a_jᵀ h_{pa(j)}(x) + b_j), or any small parametric unit, for example a random-
  Fourier unit or a 1-hidden-layer micro-MLP. Raw inputs are node 0. Parents pa(j) are any earlier nodes, so the
  graph is a DAG.
- **Ability for a context s:** a sparse Bayesian linear readout f_s(x) = W_s h_{A_s}(x), with A_s ⊂ nodes,
  W ~ N(0, α⁻¹I) and noise precision β (or a GLM/Laplace version for classification). Its log evidence
  log p(D_s | A_s) is closed-form (MacKay 1992).
- **Selection:** A_s = argmax_A [ log p(D_s | A) − γ · |closure(A)| ]. This is a speed prior: only the ancestors of
  A must be evaluated. Use greedy forward selection.

### 2.2 Learning rule

1. **Identify.** Compute a posterior over stored abilities, p(s′ | D) ∝ π_{s′} p(D | posterior predictive of
   readout s′). π is the mixing-past-posteriors prior (Bousquet & Warmuth 2002), so returning to an old ability
   costs ≈ log2(#abilities in active pool) bits. If a stored readout wins against a fresh readout by
   Bayes factor > τ, reuse it and stop.
2. **Fit.** Otherwise, fit a new readout over the *existing* frozen DAG (this is forward transfer).
3. **Grow.** If the new readout's prequential code length on held-out context data exceeds a novelty threshold,
   train candidate nodes on the residual, cascade-correlation style (Fahlman & Lebiere 1990): maximise
   |corr(h_new, residual)|, with inputs drawn from the top-r existing nodes by residual correlation. Score each
   candidate by Δ log evidence on held-out data minus its parameter bits. Admit the best iff the gain exceeds
   log2(#candidates) bits. Then **freeze** it.
4. **Certify (optional, the causal-abstraction gate).** Before a node becomes shareable, test with interchange
   interventions (Geiger et al. 2021) that swapping its value between inputs changes downstream readouts as its
   claimed role predicts. Nodes that fail stay private to their ability.

### 2.3 Persistence, protection, composition and compute

- **Stored:** nodes (θ_j, pa(j), usage counts) and readouts (A_s, posterior mean and covariance of W_s), optionally
  the raw memory.
- **Protected unit:** a readout plus the closure of its active set. All of it is immutable, so recall is exact
  once the ability is identified.
- **Composition:** new nodes consume old nodes from different abilities, and new readouts combine them. Composition
  is feature reuse, not algorithmic composition.
- **Active compute per decision:** |closure(A_s)| node evaluations (lazy), plus identification over the active pool,
  which can be indexed by approximate nearest neighbour on readout summaries.
- **Total size** grows with admitted nodes. The MDL gate keeps the growth to what reuse pays for.

### 2.4 Failure modes

1. Residual-trained nodes are task-specific, so reuse is low and the DAG bloats. This is the analogue of A's cache
   problem, and the MDL gate only partly helps.
2. Greedy evidence selection is myopic.
3. Closures deepen over the lifetime, so active compute grows. The speed prior trades this against accuracy.
4. Early poor features can be superseded but never revised (path dependence).
5. Composition is not systematic: unlike A, B cannot represent "apply ability X twice, then Y" unless a node
   happens to encode it.

### 2.5 Decisive tests

1. **Compositional teacher stream.** Targets are sparse functions of a hidden hierarchy of features, with later
   tasks using deeper features. Compare EGG against:
   - a fine-tuned MLP with the same total parameters;
   - progressive nets (Rusu et al. 2016);
   - a frozen random-feature model with kNN over raw memory, at matched active compute;
   - joint training as a reference.
   Kill if EGG's sample efficiency on deep tasks is no better than the frozen random features plus kNN at equal
   active compute.
2. **Interchange-intervention accuracy of shared nodes.** Kill the "causal abstraction" claim if certified nodes
   are not reused more often than uncertified ones.

---

## 3. A versus B, and what I would build

**A is primary.** It is the only one of the two whose units compose *algorithmically*. Its compounding has a crisp
measurable signature: falling bits per task at fixed depth, rising reach at fixed compute.

Toy evidence (RESULTS.md, 5 seeds):
- Depth-3 tasks: frozen 0.00 → libra_c 0.78 online.
- Retention 0.90; never-seen depth-3 compositions 0.93.
- Level-3 solutions cost 11.8 bits under the learned code versus 60.8 under the birth code.
- Against frozen + perfect raw memory: ahead at equal compute (oracle retrieval: 0.20) and against similarity
  retrieval at any compute (0.12 at ~75× the compute). Against *oracle* retrieval with unbounded compute it is
  level in solve rate (0.65) but ~15× cheaper per decision. So its gain over raw memory is a **compute** and
  **relevance-discovery** gain, exactly as §0.3 predicts.

The toy also shows where A breaks: absorption (p_noise = 1.0: L3 0.15), curriculum dependence (no curriculum:
nothing), and accessibility dilution (the guard fixes it only by giving up reach).

**B** is how A's leaves should be learned in perceptual domains: A's continuous leaves (1.3.6) *are* B's nodes, and
B's readouts are depth-one programs.

**The synthesis:** LIBRA with EGG-style frozen continuous leaves at the bottom and typed program composition on top.

---

## References (what is borrowed)

- R. Solomonoff (1964), formal theory of inductive inference: the universal prior that 0.1 approximates.
- L. Levin (1973), universal sequential search; J. Schmidhuber (2004), *Optimal Ordered Problem Solver*, Machine
  Learning 54: bias-optimal incremental search that reuses frozen earlier solutions (my `macro` baseline is
  OOPS-like); Schmidhuber (2002), speed prior.
- J. Rissanen (1978); P. Grünwald (2007), *The MDL Principle*; A. P. Dawid (1984), prequential analysis: the
  objective J and the prequential test for leaves.
- K. Ellis et al. (2021), DreamCoder, PLDI: the wake / sleep-abstraction / sleep-dream cycle, frontiers, retries.
- M. Bowers et al. (2023), Stitch, POPL (arXiv 2211.16605): corpus-guided compression of program corpora.
- D. Cao et al. (2023), babble, POPL (arXiv 2212.04596): library learning modulo equational theories with e-graphs
  and anti-unification. My fingerprints are a cheap observational substitute, and failure mode 2 says why the real
  thing is needed.
- M. Johnson, T. Griffiths, S. Goldwater (2007), adaptor grammars; T. O'Donnell (2015), *Productivity and Reuse in
  Language* (fragment grammars): storage-vs-computation as inference, which motivates the reuse-weighted cache.
- O. Bousquet, M. Warmuth (2002), *Tracking a small set of experts by mixing past posteriors*, JMLR 3: cheap return
  to earlier experts (retention as identification cost).
- L. Valkov et al. (2018), HOUDINI, NeurIPS (arXiv 1804.00218): a typed functional library of neural modules grown
  by program search; the template for continuous leaves.
- S. Fahlman, C. Lebiere (1990), cascade-correlation; A. Rusu et al. (2016), progressive networks; D. MacKay
  (1992), Bayesian interpolation (evidence): EGG's growth, freezing and selection.
- A. Geiger et al. (2021), causal abstractions of neural networks (interchange interventions): the certification
  gate.
- A. Albarghouthi, S. Gulwani, Z. Kincaid (2013); A. Udupa et al. (2013), TRANSIT: observational-equivalence
  pruning in enumerative synthesis.
- B. Schölkopf et al. (2021), *Toward causal representation learning*: sparse mechanism shift, which motivates
  small per-segment structural deltas.
