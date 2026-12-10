# Team D — synthesis: can a learner discover reusable mechanisms and compose them without being given the layout?

Research question C (DIRECTIVE Part 7 §9), Family 3 (§13). Date: 2026-12-10.

**Sources.** Full text of every paper below was read, including appendices. Official code was read for Mendez & Eaton
(`Lifelong-ML/Mendez2020Compositional`), LMC (`oleksost/LMC`), Mittal (`sarthmit/Mod_Arch`), Csordás
(`RobertCsordas/modules`), HNET (`chrhenning/hypercl`) and DreamCoder (`ellisk42/ec`). The routing code read was
Rosenbaum's later PyTorch library (`cle-ros/RoutingNetworks`), which may not be the code behind the 2018 tables.

Three Team-D helper read-outs of these primary sources fed this document (2026-12-10). Numbers marked (fig) exist
only in the papers' figures; [unverified] marks anything the read-outs could not confirm. Lab context:
`lit/CONSOLIDATED_REVIEW.md` M11 / Q3 / Q4 / Q7 and `lit/C_modular_plasticity_crl.md` §2.2-2.4 already graded
"compositional generalisation only with given structure" as E {struct}.

This document corrects that review in two places:
- **LMC's compositional OOD result is weaker than the review states.** It uses test-set model selection, per-OOD-task
  normalisation, a 200-step BatchNorm warm-up on OOD test data, and the task id to pick the head.
- **CompoSuite's oracle-structure agent loses to a monolithic agent at low coverage.** It reaches 0.08 zero-shot
  success when trained on 56/256 combinations, against 0.18 for the monolithic agent. "Structure given ⇒ composition
  works" therefore holds only at high coverage.

---

## Part 1. The eleven questions, paper by paper

Abbreviations for the eleven questions:
- (1) problem actually solved
- (2) persistent information retained
- (3) assumptions that make it work
- (4) information at inference
- (5) does the representation learn
- (6) can it grow
- (7) are acquired capabilities protected
- (8) positive forward transfer
- (9) survives restarts
- (10) tested at realistic scale
- (11) why it cannot already solve our objective

**Our objective (for question 11).** Discover unknown reusable nonlinear mechanisms from an opaque task stream: the
task id is given, the task's composition is not. Compose them few- or zero-shot on held-out depth-2/3 functional
compositions. Keep old mechanisms. Recognise when a new mechanism is needed.

### 1.1 Mendez & Eaton, Lifelong learning of compositional structures (ICLR 2021)

**Mechanism.**
- k shared components {m_i}. A task model is f^(t) = D^(t) ∘ Σ_i ψ_{i,1} m_i ∘ … ∘ Σ_i ψ_{i,k} m_i ∘ E^(t).
  - This is soft layer ordering: ψ is a per-task softmax over components at each of k depths.
  - There is also a soft-gating variant, where ψ is an input-dependent per-task gate.
- Algorithm 1:
  1. Train the first 4 tasks jointly with random one-hot structures.
  2. Per task, *assimilation*: 99 epochs on ψ (and, in the code, the task's own encoder/decoder) with components
     frozen.
  3. *Accommodation*: 1 epoch on the components (NFT / EWC / ER), with ψ frozen.
- *Component dropout*:
  - Every task trains a temporary new component, masked with −∞ for all earlier tasks.
  - It is kept iff validation accuracy with it exceeds accuracy without it by a relative 5 %.

**Numbers.** Soft ordering + ER:

| | CIFAR (20 tasks) | MNIST |
|---|---|---|
| Dyn+Comp | 77.6 | 97.6 |
| Comp | 58.7 | 96.5 |
| Joint | 65.8 | 94.2 |
| No-comp | 51.6 | 91.2 |

- With frozen components plus expansion: 78.4 on CIFAR.
- CIFAR ends with **19.1 components after 20 tasks**, nearly one per task, each used by about one task.
- Held-out-primitive "Objects" tasks are trained, not tested zero-shot. The gain there is only 1-2.5 points.

**The eleven questions.**
1. Stability vs plasticity for task-incremental supervised learning, with a shared soft-modular trunk.
2. Components, per-task ψ / E / D, ER buffers or KFAC factors.
3. Task id and boundaries; a diverse first 4 tasks; equal-shape components; infrequent accommodation (adapting
   more often is worse, Fig. F.6).
4. Task id.
5. Yes: components are adapted once per task.
6. One component per task at most, decided post hoc. Depth is fixed at 4 with no identity component.
7. Masks for new components; frozen structures; ER/EWC for shared components (NFT has no guarantee).
8. Qualitative only (Fig. 2). Without expansion, forward accuracy is *below* joint.
9. No: buffers and KFAC state are not checkpointed.
10. No: 4-layer nets, ≤ 50 tasks.
11. Several reasons:
    - There is no few- or zero-shot test on held-out compositions; every task gets 99 epochs and its own E/D, which
      can absorb anything.
    - Structure is a dense convex mixture that is never made discrete.
    - "Is a new component needed?" is answered by training one for every task and checking validation afterwards.

### 1.2 CompoSuite (CoLLAs 2022) and modular lifelong RL (Mendez, van Seijen & Eaton, ICLR 2022)

**Mechanism.**
- 256 robot × object × obstacle × objective tasks.
- The compositional agent is a **hand-given chain** obstacle → object → objective → robot of 16 MLP modules. Each
  module reads its own state factor plus the previous module's output.
- A multi-hot task descriptor selects the modules.
- ICLR 2022:
  - Structure is found by exhaustive search over all module combinations (10 rollouts each), or given.
  - A copy of the selected modules is trained with PPO, then the shared modules are updated offline with BCQ on
    replay of every task that uses them.

**Numbers (zero-shot success on held-out combinations).**

| Training set | Compositional | Monolithic |
|---|---|---|
| 224/256 combos | **0.88** | 0.41 |
| 56/256 combos | 0.08 | 0.18 |
| ∩IIWA | 0.12 | 0.49 |
| every "only one training task contains element X" split | 0.00-0.01 | — |

**The eleven questions.**
1. Functional composition with a known graph.
2. Module weights (+ BCQ buffers).
3. Structure, depth, module count and state factorisation given; dense coverage of combinations.
4. Descriptor or task id.
5. Yes.
6. No.
7. BCQ replay (ICLR 2022).
8. Yes, from figures.
9. Not assessed.
10. 256 tasks, about 12 days on 224 processes.
11. Everything structural is given. Even then, zero-shot composition needs most of the combination space: a module
    trained in one context does not work in another. CompoSuite is direct evidence that **interface / coverage**,
    not structure, is the binding constraint once structure is given.

### 1.3 Ostapenko et al., Local Module Composition (NeurIPS 2021)

**Mechanism.**
- Each layer's output is x^(l) = Σ_m w_m f_m(x^(l-1)), with w = softmax(−L_struct,m).
  - L_struct,m is the reconstruction loss of a per-module autoencoder that reconstructs the module's input from its
    output.
  - In the code this is multiplied by a *batch-mean* prior.
- Growth: a new module is added at a layer only when *all* (frozen) modules there flag the batch as an outlier,
  z = (mean_batch L_struct − μ)/σ > z′. z′ is tuned per stream (1.5-8).
- After a projection phase, everything is frozen permanently at the task boundary.

**Numbers.**

| Stream | LMC | MNTDP | Note |
|---|---|---|---|
| S⁻ | 67.2 | 66.3 (task-aware) | — |
| S_out (same inputs, permuted labels) | 55.1, F −7.1 | 65.8 | — |
| S_long (100 tasks) | 63.9 (32 modules) | 68.9 (142 modules) | Accuracy *falls* to ~61 % as modules grow to 98 (Fig. 5) |

**The eleven questions.**
1. Task-id-free module selection and growth for input-distribution shifts.
2. Frozen modules, structural nets, z-statistics, heads.
3. Tasks differ in **input distribution**; task-pure test batches; known boundaries.
4. Nothing (LMC(A)) beyond batch purity.
5. Only new modules learn.
6. Yes.
7. Hard freezing.
8. Mixed: positive on S⁻ and S_in, negative on S⁺ and S_out.
9. Mostly (explicit buffers).
10. No.
11. Growth and routing are *input-novelty* tests, blind to the input→output function. All our tasks share one input
    distribution, so LMC would never add a module. Its OOD-composition result relies on test-time BatchNorm warm-up,
    per-task normalisation, test-set selection and the task id choosing the head.

### 1.4 Rosenbaum et al., Routing networks (ICLR 2018) and the challenges paper (2019)

**Mechanism.**
- A router (an RL agent) picks one block per depth from state (v, t, i). Hard selection; blocks are trained by backprop
  along the chosen path.
- The best variant is *tabular* WPL indexed by (task, depth) only, i.e. input-independent:
  - CIFAR-MTL: 60 vs cross-stitch 53.
  - Routers that read the activation score 20-25.
- 2019 diagnosis of the failure modes:
  - Router/module chicken-and-egg: a single router without meta-information is at chance.
  - Rich-get-richer module collapse: entropy → 0 within 10 epochs when dispatched on activations.
  - Value lock-in.
  - The flexibility dilemma: input-dependent routing overfits (train > 99.5 %).
  - Optimiser state that depends on the path taken: only plain SGD is stable.

**The eleven questions.**
1. Multi-task interference via hard per-task block selection.
2. Blocks plus policy tables.
3. Task label for routing, fixed depth, blocks = tasks, joint i.i.d.
4. Input + task id.
5. Yes.
6. No.
7. No.
8. Not measured.
9. Checkpointable.
10. No.
11. Routing works only on low-dimensional meta-information (the task id). That yields a per-task path, not
    sub-task mechanisms. Unseen compositions need a new agent. No novelty detection.

### 1.5 Mittal, Bengio & Lajoie, Is a modular architecture enough? (NeurIPS 2022)

**Mechanism (a benchmark of rule mixtures).**
- Data: y = α_c x₁ + β_c x₂ (and attention / switching-LDS variants). The rule id c is given to every component.
- Monolithic ⊇ Modular (soft mixture) ⊇ Modular-op (routing from c only) ⊇ GT-Modular. These are proven nested
  function classes.
- Metrics:
  - Collapse: C_A, C_W.
  - Alignment: Hungarian-matched L1 between rule→module and identity.
  - Inverse mutual information.

**Findings.**
- GT-Modular wins most of the time.
- Learned modular beats monolithic "not by a huge gap", and only with many rules.
- Collapse and misalignment grow with the number of rules, *even when routing sees only the rule id* (Modular-op).
- All values are in figures (fig).

**The eleven questions.**
1. Diagnostic and metrics.
2. Weights.
3. Number of rules known, rules equiprobable, infinite data, linear rules.
4. x + rule id.
5. Yes.
6. No.
7. Not studied.
8. Not studied.
9. Not applicable.
10. Toy.
11. Flat mixtures, not functional composition. No held-out combinations (listed as future work). Module count given.

**Most relevant finding for us.** Backprop through a soft router does not recover the rule→module assignment, even
with the rule id in hand.

### 1.6 Csordás, van Steenkiste & Schmidhuber, Are neural nets modular? (ICLR 2021)

**Mechanism.** Learned binary weight masks (Gumbel-sigmoid, straight-through) on a frozen trained net find the weights
each sub-function needs. P_specialize and P_reuse are measured by accuracy drops when a mask or its inverse is applied.

**Findings.**
- Double addition: the network learns the *same* function twice on disjoint hidden weights. Inverted masks still score
  ~90 % on both pairs.
- SCAN: networks keep combination-specific weights (e.g. half the I_JUMP output weights are removed by the add-jump
  mask). This holds even though pre-training on the i.i.d. split covered every rule.
- Permuted MNIST: < 20 % sharing until capacity saturates. A prior biased toward old weights forces sharing.
- Sharing tracks where inputs and outputs sit, not how similar the functions are. Networks "find it hard to represent
  data similarly along different information routes".

**The eleven questions.**
1. Diagnosis.
2. Masks.
3. Known sub-task decomposition.
4. Task id selects the mask (permuted MNIST).
5. Analysis: no.
6. Into free capacity only.
7. Frozen weights.
8. Small.
9. Yes.
10. Moderate (ResNet-110, Transformers).
11. Requires the decomposition. Its main finding is that standard nets violate P_reuse, which compositional
    generalisation needs.

### 1.7 von Oswald et al., Continual learning with hypernetworks (ICLR 2020)

**Mechanism.**
- Θ_target = f_h(e_t, Θ_h).
- New-task loss + (β/(T−1)) Σ_{t<T} ‖f_h(e_t, Θ_h*) − f_h(e_t, Θ_h + ΔΘ_h)‖². This pins each stored embedding's
  generated weights.
- Chunking gives compression ratios < 1.
- Task inference by minimum predictive entropy (HNET+ENT) or by replay (HNET+R / TIR).

**Numbers.**

| Benchmark | HNET | Comparison |
|---|---|---|
| PermutedMNIST-100 (TIR) | 96.0 | — |
| [1000,1000] target | 94.98 | HAT 86.04 |
| Split CIFAR ResNet-32 | 82.34 final | 82.36 during |
| S-CL3, HNET+ENT | 69.48 | entropy inference fails when tasks overlap |

**The eleven questions.**
1. Task-incremental forgetting.
2. Θ_h, frozen embeddings, a snapshot.
3. Boundaries, task id at training, one target architecture fits all tasks.
4. Task id or entropy search.
5. Yes.
6. One embedding per task, fixed capacity.
7. Soft, through the output regulariser.
8. Modest.
9. Yes.
10. ≤ 250 MNIST tasks, 6 CIFAR tasks.
11. A task is one *point* mapped to a monolithic weight vector. Interpolating embeddings blends parameters of one
    fixed-depth network; it is not g∘f. Fig. 4b shows finite high-accuracy regions per task with degradation between
    them. No novelty criterion.

**Prediction for our benchmark.** Fitting only a new embedding from k shots (our `conv_joint`
`adapt_mode="emb"` control) will fail on held-out compositions unless the network has internally become
compositional.

### 1.8 Neural module networks: Andreas et al. (CVPR 2016, NAACL 2016), Hu et al. N2NMN (ICCV 2017), Bahdanau et al. (ICLR 2019)

**Mechanism.**
- Typed modules (attend, re-attend, combine, classify, measure) assembled into a tree by a parser.
- D-NMN enumerates parse-derived candidate layouts and scores them with a learned scorer trained by REINFORCE.
- N2NMN emits layouts with a seq2seq policy:
  - from scratch 69.0 on CLEVR (compare-attribute questions at chance);
  - cloning expert layouts 78.9;
  - cloning + policy search 83.7.
- Bahdanau (SQOOP):
  - the *tree* layout generalises at near 0 % error from 1 rhs/lhs;
  - the *chain* layout sits at ~47 % (chance) even at k = 18.
  - **Learned layout induction converges to the wrong layout** from a chain-biased start: 47.5 % error, p(tree) → 0.
  - A 0.5/0.5 mixture never resolves. Its tree branch is 99 % accurate, its chain branch ~60 %.

**The eleven questions.**
1. Compositional VQA with layouts from language or experts.
2. Tied module weights + layout policy.
3. Hand-typed module inventory; parser / expert layouts; i.i.d. joint training over many compositions.
4. Question + image.
5. Modules yes.
6. No.
7. No.
8. Weak (joint extrapolation).
9. Yes.
10. Realistic data, supplied structure.
11. Structure is supplied. When it is learned, it settles into wrong layouts precisely in the low-coverage regime.

**The single most useful fact.** The right discrete layout exists inside a soft mixture (99 % branch). An *explicit*
held-out comparison of discrete candidates would have picked it; gradient / policy learning did not.

### 1.9 Ellis et al., DreamCoder (PLDI 2021), with Stitch (POPL 2023)

**Mechanism.** Wake-sleep over a library D (programs) and a recognition model Q(ρ | x).
- **Wake:** enumerate programs in the order Q gives, keep ≤ 5 per task.
- **Abstraction sleep:** maximise log P[D] + Σ_x log Σ_{ρ∈B_x} P[x|ρ] max_{ρ′→ρ} P[ρ′|D,θ] − |θ|₀ − λ·size(D)
  over refactorings found with version spaces.
  - Code: score = log-likelihood − aic·|D| − structurePenalty·Σ size.
  - An invention is accepted if it does not lower the score. Inventions are never deleted.
- **Dream sleep:** train Q on replays and on fantasies, i.e. programs sampled from the library and executed.
- **Stitch:** finds the same kind of abstraction by top-down branch-and-bound, 3-4 orders of magnitude faster.

**Numbers.**
- Text editing: 3.7 % → 79.6 % solved.
- LOGO and towers: about 100 % with the full system, ≤ 60 % for every ablation.
- Library depth correlates with tasks solved (r = 0.79).
- Compute: about a day on 20-100 CPUs per domain.

**The eleven questions.**
1. Learning a DSL plus a search policy from a corpus of synthesis tasks.
2. Library (monotone), θ, beams, Q.
3. The base language can express every task; likelihoods are crisp; graded curriculum.
4. Task specification + library + Q.
5. Library yes; primitives are symbolic and fixed.
6. Yes.
7. Yes (never deleted).
8. Yes, the core result.
9. Yes.
10. Small.
11. Abstractions are refactorings of *existing* symbolic programs, so a new nonlinear mechanism can never appear.
    Unsolved tasks contribute nothing, so there is no "a new primitive is needed" signal. Exact 0/1 likelihoods.

---

## Part 2. Why learned modularity usually fails to discover the generating modules

Assembling the evidence, failure has **seven separable causes**. Each paper exposes a subset; none of the papers
removes all of them.

**F1. Indifference of the loss (non-identifiability).**
- Modular function classes are nested inside monolithic ones (Mittal App. B). Any decomposition, including "one
  module does everything", fits the training tasks equally well.
- Without a term that prefers the generating decomposition, gradient descent lands wherever initialisation and
  capacity push it.
- Every soft-mixture method has this problem: Mendez soft ordering, LMC, Mittal Modular.

**F2. Absorption by over-flexible components.**
- If a single module (or a task-specific encoder/decoder, or a per-task embedding) can represent a whole composite,
  nothing forces the composite to be factored.
- Evidence:
  - Mendez's per-task E/D;
  - Mittal's "one module covers two rules";
  - Csordás' combination-specific weights in SCAN;
  - HNET's one-point-per-task embedding.
- This is the cause most often missed. It is not a router problem; it is a **capacity-placement** problem.

**F3. Router/module co-adaptation and rich-get-richer collapse.**
- A router cannot assign credit to random modules. Modules trained on mixed activations interfere.
- The module chosen first gets more gradient and is chosen more.
- Evidence: Rosenbaum 2018 single agent; Rosenbaum 2019 Fig. 20; Mittal Fig. 5.

**F4. Continuous relaxations do not become discrete.**
- Soft layer ordering, soft gating and marginalised layouts stay mixed: Mendez reports no compositionality metric,
  and the Bahdanau 0.5/0.5 mixture never resolves.
- A mixed structure generalises like the mixture, not like its best branch.

**F5. No shared interface.**
- Reuse requires that a module sees *the same representation* whichever route the data took. Standard nets do not
  learn this (Csordás §3.4).
- CompoSuite modules trained in one context fail in others even with the oracle structure (∩IIWA 0.12, single-context
  elements 0.00-0.01).
- Routing networks pass one fixed vector, so a block must know which slot it operates on.

**F6. Coverage.**
- With the oracle structure, zero-shot composition needed 224/256 combinations (0.88). At 56/256 it was worse than
  monolithic (0.08 vs 0.18).
- A module only learns the function on the inputs its contexts produced. If different contexts produce different
  intermediate distributions, the module is wrong out of context.

**F7. Novelty tested on inputs, not functions.**
- LMC's z-score, CoPE probes, DEN loss thresholds and CN-DPM likelihoods all test input density.
- When tasks share inputs and differ in the mapping, no growth happens (LMC S_out 55.1 vs 65.8).
- Mendez's component dropout tests function, but only after training a candidate for every task.

## Part 3. What would make it succeed (and what combining the papers' mechanisms gives)

Each condition below removes one failure cause. Each is already present in *some* paper; the combination is new.

**C1 (against F2, F1): bound module capacity below task complexity.**
- If a module cannot represent a depth-2 composite, a depth-2 task *must* be explained by two modules.
- On a tape, a radius-1 module cannot express a radius-2 function: **locality is an MDL bottleneck that is free of
  tuning**.
- In general form: modules whose description length is less than that of the composites.
- Combined with discrete selection (C3), F1 disappears, because the generating decomposition is the only one that
  fits within the capacity bound (up to interface symmetry).
- No per-task E/D, and no per-task embeddings that feed modules: these are absorbers.

**C2 (against F5, F6): a shared, pinned interface.**
- Modules read and write one common representation (here, token distributions on the tape). Data-space depth-1 tasks
  pin it (NMN attention maps are such an interface).
- Coverage is solved if every context presents the same intermediate distribution.
- In our benchmark this holds by construction: permutive rules preserve the uniform measure. The benchmark therefore
  isolates discovery and composition from coverage. A harder variant can relax this later.

**C3 (against F3, F4): discrete structure search, scored by held-out likelihood, over frozen modules.**
- This is Mendez's assimilation made discrete, CompoSuite's Comp+Search, and D-NMN's candidate scoring, minus their
  learned policies.
- Bahdanau's 99 % tree branch shows explicit comparison finds what gradient routing misses.
- Cost: K^d programs (8 primitives, depth ≤ 3 → 584 programs), each scored by one forward pass on the task's data. This
  is cheap. Beyond about depth 4, a DreamCoder-style recognition model Q(prog | data), trained on fantasies from the
  library, amortises the search.

**C4 (against F7): growth by an explanation test on the function.**
- Add a new module iff:
  1. the best library program's held-out likelihood is below what a correct program achieves, and
  2. some program with **one** new module in some position raises the held-out likelihood by more than the new
     module's description length.
- This is DreamCoder's acceptance rule applied to *explanation*, not compression. It is Mendez's component dropout
  made a priori and positional.
- A low held-out likelihood on known inputs is a *function*-novelty signal, which LMC's input density cannot give.

**C5: protection of the unit that is reused.**
- Freeze a module once it is consolidated (LMC, Mendez FM was best on CIFAR: 78.4; DreamCoder never deletes).
- The protected unit is the module's function on the shared interface. Because the interface distribution is the
  same in every context (C2), protecting the module on its interface distribution protects it everywhere. This is the
  missing condition behind F-R-1 (protecting samples is not protecting a function).
- Refinement of an imperfect module is allowed only under replay of the tasks that use it (ICLR 2022 BCQ-style) and
  only if no old task's held-out likelihood drops.

**C6: compression growth (higher-level mechanisms).**
- Frequently co-occurring sub-programs become library entries (Stitch fragment mining; at depth ≤ 3 there are no
  lambdas, so counting contiguous sub-sequences suffices).
- A macro adds no parameters: it is a call graph over frozen modules. It shrinks the search space and the prior cost of
  programs that use it.

**C7: curriculum.** Simple tasks first (DreamCoder's graded corpus; NMN SHAPES). Our stream has a curriculum preset and
a shuffled preset, to measure how much the curriculum matters.

**What the combination predicts and where it will break.**
- With C1-C5, a learner should recover each primitive as one module and solve every held-out program whose primitives
  it owns, from a handful of shots (the k shots only select the program).
- Monolithic nets, HNET-style embedding fitting, and memorisers cannot: they need about V^(2d+1) patterns per new
  composite.
- Predicted failure points:
  1. **Primitives that only appear after a non-injective module.** For example, a latent primitive seen only as
     P_known ∘ P_latent (latent first). Its learned module is constrained only up to P_known's many-to-one map, so it
     may be wrong alone (the `hprim` held-out group tests exactly this).
  2. **Two unknowns in one task.** One new module per explanation is a deliberate restriction; such tasks are
     postponed until one of the unknowns is learned elsewhere.
  3. **Search cost.** It grows as K^d. Depth-4+ or a large library needs the amortised proposer.
  4. **An imperfect early module.** For example, one learned from few windows can make a correct program score below
     threshold and trigger a spurious new module (library bloat; the LMC failure in a new guise). A refinement
     hypothesis ("an existing module is slightly wrong") must compete with the "new module" hypothesis under the same
     MDL criterion.
  5. **Capacity bound vs reality.** On real data there is no exact locality. Then the bound becomes an explicit
     description-length penalty, and F1 partly returns.
- These are the decisive tests for PROPOSAL_D1.

**Contradicting evidence, and why it is honest to keep it.**
- Mittal: modular helps only with many rules.
- CompoSuite: at low coverage, compositional < monolithic.
- Mendez: on CIFAR, expansion degenerates to a component per task.
- All three say that *if the world is not compositional in the learner's module class, the modular learner pays
  for its bias*.
- Tier 2 makes the world compositional by design. A Tier-2 win is therefore a statement about *discovery given a
  compositional world*, not about real data. Transfer to Tier 1/3 data must be tested separately (the next question
  for Family 3).

---

## Part 4. What the first Tier-2 experiments say about this synthesis (Team D, 2026-12-10, dev seeds)

Numbers: PROGRESS.md "Results" and LOG.jsonl (team D).

1. **C3 (discrete search over frozen modules) is the component that matters, not the module class.**
   - `soft_modular_joint` has EGL's *exact* module class (radius-1 modules), its interface and K ≥ K_true modules.
     It is trained i.i.d. on all stream data, the most favourable regime for gradient-learned structure.
   - It stays near chance on trained composites and on every held-out group.
   - EGL, with the same modules, scores ≥ 0.95 on every held-out group.
   - This is F3/F4 reproduced in a clean setting. With the right module class and abundant compute, continuous
     relaxation still does not become the generating structure.
2. **The capacity bound (C1) is necessary in this regime, but in a different way than Part 3 framed it.** At 96
   tapes per task, radius-2 modules cannot even be *fitted*: a radius-2 table has 7,776 patterns. So "absorption" is
   prevented by sample complexity before any MDL argument is needed. The bound's real role here is to make each module
   *learnable from one task*, which is the condition for growth by one module.
3. **Function-novelty growth (C4) works and does not bloat, on clean data with a curriculum.**
   - In every calib seed, 8 modules for 8 true primitives, all aligned, growth precision 1.0.
   - Deferral resolves tasks with two unknowns or a "new-before-known" order (D-F3).
   - The acceptance test, not deferral, is what prevents bloat (D-F8).
   - It breaks in three ways:
     - Absolute acceptance thresholds under target noise (D-F9).
     - Per-task evidence below a module's description length, i.e. low data or a large alphabet (D-F4, D-F6).
     - A bounded deferral store without a curriculum (D-F5).
   - All three are failures of *deciding* with too little or noisy evidence per task. They point to the same
     missing piece: MDL acceptance pooled over the pending tasks, with an error model.
4. **Compression growth (C6) extends reach at fixed search width, by construction.** Depth-4 held-out programs go
   from 0.00 (before macros, or without macros) to 0.95 (after macros). The *value* is reach per search cost:
   - with macros, ≤ 3 symbols over about 9-10 symbols, ≈ 1,000 programs;
   - without them, exhaustive depth 4 over 8 modules, 4,680 programs.
   - This is not new capability in principle.
5. **What the synthesis did not anticipate.**
   - Gradient fitting of a new module through a frozen suffix fails (D-F3). Inverse problems through frozen modules
     need inference over the hidden intermediate (EM / search), not more gradient.
   - The interface must be *pinned* (C2) for growth to compose: depth-1 tasks pin it here. A primitive first met only
     under a non-injective neighbour still came out right in every seed (hprim ≈ 0.99). That is because permutive
     rules are nearly injective on cyclic tapes, which is a property of this generator, not a general guarantee.

---

## Part 5. Wave-2 lessons (Team D, 2026-12-10)

1. **Every structural decision must be relative to its alternatives.**
   - Absolute bars broke three separate decisions: explanation, growth and frame alignment (D-F9, D-F10).
   - Code-length comparisons, with an explicit error model, fixed all three (H-C4).
   - This is DreamCoder's acceptance rule plus an error model, applied to explanation as well as compression.
2. **A module should be a cumulative sufficient statistic, not a frozen fit.**
   - Count tables refined by every later task that ends with the module turned per-task brittleness (low data,
     V = 8) into near-exact modules.
   - Without refinement, lowdata h2 is 0.32; with it, 0.91.
   - This is the lab's "exact cumulative statistics" line (RLS / ridge) used *inside* a compositional learner.
     There, unlike on fixed features, it learns new mechanisms.
   - Protection becomes monotone evidence accumulation instead of freezing. Measured forgetting stays ≤ 0.014.
3. **Compositional structure can teach a perceptual representation without labels.**
   - The pieces: hard EM against discovered rules, frame alignment by composition, and continued refinement under
     each context's program.
   - Together they reach the supervised-label accuracy of the same net (0.942 vs 0.944-0.947). Self-training does
     not (0.901).
   - With the same feedback, a frozen pretrained encoder is still the better feature source (CLIP 0.977). The
     contribution is the *label-free readout learned from composition*, not better features.
   - This is the first Team-D result that touches representation learning. It is consistent with the lab frontier
     ("frozen pretrained encoder + exact head is the strongest practical system"), but here the head is trained by
     the library learner's own structure.
4. **"Oracle layout" is not a ceiling when the oracle's modules learn worse than the learner's.**
   - The neural NMN given the programs loses to layout-free EGL v1 at low data (lowdata h2 0.62 vs 0.91).
   - Benchmarks must report the oracle condition with the *same* module learning rule as the candidate. Otherwise
     the label hides a weaker learner (compare F-K-3).
