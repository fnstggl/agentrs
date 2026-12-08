# LIT-D: New architectures, LLM continual learning, test-time learning, unconventional directions

Team LIT-D, 2026-12-08. Scope: DIRECTIVE Part 1 §3 "New neural architectures", the Part 2 LLM-continual-learning
team, Part 2 §4 "unconventional research directions", and repository investigation (§4) for these.

Machine-readable records: `kb/papers_D.jsonl` (110 papers, every one fetched: arXiv abstract page or API, Crossref
DOI record, NeurIPS proceedings page or Europe PMC full text) and `kb/repos_D.jsonl` (8 repositories with commit
SHAs). Paper keys in this file (e.g. `lin2025sparsememoryft`) refer to `papers_D.jsonl`. Every claim has a tag
(README rule 5). I read full texts (arXiv HTML) for Titans, Nested Learning, SEAL, sparse memory finetuning, *When
Does Continual Learning Require Learning*, TTT-E2E, In-Place TTT, SDFT, RL's Razor, TTT layers, ATLAS, Miras,
LoRA-learns-less, editing-at-scale, AlphaEdit, Memory Layers at Scale, SDM continual learner, fly model,
hypernetwork CL, OML, ANML, Voyager, C-FSCIL, the HDC survey part II and Song et al. 2024. For the other papers I
checked metadata and abstracts only. The `evidence` field of each record says which.

## 0. Summary

1. **Test-time-training and fast-weight architectures (Titans, TTT layers, ATLAS, Miras, TTT-E2E, In-Place TTT)
   do not accumulate knowledge across episodes.** Their "learning at test time" writes into a per-sequence state
   that restarts from a trained initialisation (M_0 / W_0) for every new sequence. All slow weights are frozen at
   deployment. Nothing survives a process restart unless the caller serialises the state, and none of the papers
   evaluates that. [EMP-src] [CODE `titans_pytorch/neural_memory.py:605-607@35a549f`] Under the DIRECTIVE §16 test
   (fresh process, episodic retrieval disabled), these methods show no parametric learning beyond their
   pre-training.
2. **Nested Learning / Hope gives no guarantee against forgetting.** Its continual-learning evidence is
   in-context, there is no official code, and in 2026 the same authors moved to replay, distillation and growth
   ("sleep"). [PR NeurIPS 2025 version] [PP 2606.03979] It is a useful vocabulary for multi-timescale design, but
   it is not evidence that this design prevents forgetting.
3. **The strongest LLM-scale evidence for genuine parametric accumulation comes from sparsely addressed write
   targets.** Sparse memory finetuning updates only memory slots that are frequently used by the new data and
   rarely by pretraining data. On a stream of 1000 facts the held-out NaturalQuestions F1 dropped 11 %, against 89 %
   for full fine-tuning and 71 % for LoRA, at equal acquisition. [PP `lin2025sparsememoryft`] One partial
   replication on a retrofitted 0.5B model exists [PP `goyal2026improvingsmf`]. An N-gram-table write target
   showed representation drift that stops growing after the first task, while LoRA drift keeps accumulating
   [PP `wu2026ngramdrift`]. Communities that do not cite each other arrived at the same structure: frozen or
   stable encoder → sparse key addressing → local value writes. Examples are SDM (`bricken2023sdmcl`), the fly model
   (`shen2023fly`), DKVB (`trauble2023dkvb`), GRACE and product-key memories.
4. **Sparse is not the same as independent.** Writes interfere again through rows read by every input ("hub
   rows"), through shared normalisers and output biases, and through drift of the address encoder.
   [PP `wu2026deltangram`] [PR `bricken2023sdmcl` ablations and limitations] Any additive design must protect
   these shared paths explicitly.
5. **Exact local writes do not compose by themselves.** ROME and MEMIT collapse under sequential edits in two
   phases, first gradual and then abrupt [PR `gupta2024editingscale`, `yang2024butterfly`]. Projecting each write
   onto the null space of the protected keys (AlphaEdit) [PR] or constraining the norm [PP] extends the regime to
   thousands of edits (2,000 for AlphaEdit, 10,000 for the norm constraint). The protected subspace then
   saturates. This is the directive's Jacobian null-space idea, already deployed inside LLMs.

The rest of this file gives the evidence, a persistence taxonomy, the cost of each "additive" structure, the 10
most decision-relevant findings for CAM, the open questions, and what I could not verify.

## 1. A persistence taxonomy: where does learned information live after the episode?

The directive separates genuine parametric learning from contextual and episodic memory. For the methods in this
area the deciding question is: **after the episode ends and the process restarts, which tensors have changed, and
were they shared with old knowledge?**

| level | what changes at deployment | survives restart? | shared with old knowledge? | examples (keys) |
|---|---|---|---|---|
| L0 context | prompt/context, external store | only if the store is persisted (episodic) | no | ACE/GEPA (in `harrington2026whencl`), Voyager skill library (`wang2023voyager`), RAG (`ovadia2023ftvsrag`) |
| L1 per-sequence fast weights | an inner-loop weight state, reset to a learned initialisation per sequence | no (not designed to) | no: slow weights frozen | Titans, ATLAS, Miras, TTT layers, TTT-E2E, In-Place TTT, ACL, differentiable plasticity, fast weights (`behrouz2025titans`, `behrouz2025atlas`, `behrouz2025miras`, `sun2024tttlayers`, `tandon2025ttte2e`, `feng2026inplacettt`, `irie2025acl`, `miconi2018diffplasticity`, `ba2016fastweights`) |
| L2 isolated parametric artifacts | a per-item adapter, cartridge, mask, embedding or codebook entry, then routing | yes | no, except through routing | Cartridges, Doc-to-LoRA, per-task LoRA, supermasks, hypernetwork task embeddings, GRACE codebook, WISE side memory (`eyuboglu2025cartridges`, `charakorn2026doc2lora`, `wortsman2020supsup`, `vonoswald2020hnet`, `hartvigsen2023grace`, `wang2024wise`) |
| L3 writes into shared weights | weights used by old knowledge | yes | yes: forgetting must be controlled | SEAL (merged LoRA), SFT, SDFT, RL fine-tuning, ROME/MEMIT/AlphaEdit, sparse memory finetuning, CMS slow levels, Delta N-gram patch |
| L4 structural accumulation | a new unit or abstraction; old ones frozen and kept | yes | old units are read, not written | cascade-correlation, ART recruitment, DreamCoder/Stitch/LILO libraries, HOUDINI module library, GradMax growth (`fahlman1990cascor`, `carpenter1987art`, `ellis2021dreamcoder`, `valkov2018houdini`, `evci2022gradmax`) |

Only L3 and L4 meet the directive's definition of cumulative parametric learning. L2 is parametric and retains
perfectly while its item is selected, but it accumulates only in the sense of a growing set of items, and it moves
the whole problem into routing. L1 is parametric in form and episodic in persistence.

## 2. Test-time and fast-weight methods: what exactly persists

For each method I answer the brief's four questions: are slow weights updated online, what is reset, does
knowledge survive a restart, and is task identity needed.

| method | slow weights updated online? | state written at test time | reset | survives restart? | task identity |
|---|---|---|---|---|---|
| Titans (`behrouz2025titans`) | no: W_K, W_V, W_Q, gates, persistent tokens and M_0 are outer-loop parameters | MLP memory M_t: momentum gradient step on ‖M(k)−v‖² with weight decay (forget gate) | per sequence, from M_0. The paper calls it "contextual memory" (§3.3). [EMP-src] In the unofficial code, `state=None` initialises from the learned parameters [CODE `neural_memory.py:553-561,605-607@35a549f`] | no; it would need explicit serialisation of `NeuralMemState`, which neither the paper nor the code evaluates | no |
| ATLAS, Miras (`behrouz2025atlas`, `behrouz2025miras`) | no | memory state optimised on a window of tokens (ATLAS) or under a chosen objective and retention regulariser (Miras) | per sequence | no | no |
| TTT layers (`sun2024tttlayers`) | no | W (linear or MLP). The paper: "W is merely a hidden state, not a parameter" | per sequence | no | no |
| TTT-E2E (`tandon2025ttte2e`) | no (meta-learned initialisation) | real MLP weights of the last quarter of the blocks, updated by next-token gradients; attention, embeddings and norms frozen | per document. Training drops documents shorter than 8K "to avoid resetting the updated MLPs across document boundaries" | no | no |
| In-Place TTT (`feng2026inplacettt`) | no | W_down of existing MLP blocks, chunk-wise | per context | no | no |
| Nested Learning / Hope (`behrouz2025nested`) | partly: CMS block l updates every C^(l) tokens (Eq. 71) | all CMS levels, at their own frequencies. Hope adds self-modifying Titans | the nested variant re-initialises a block after its context. Whether the slowest level persists across documents at deployment is **not specified** | not evaluated. In the unofficial code, CMS updates write module parameters in place (they would persist in a checkpoint), or alternatively resettable deltas [CODE `hope/block.py:633-666`, `fast_state.py:30-39@56463f3`] | no |
| ACL (`irie2025acl`) | no | in-context state of a self-referential weight matrix | per stream | no | boundaries in context |
| Differentiable plasticity / Backpropamine | no | Hebbian traces | per episode | no | no |
| FwPKM (`zhao2026fwpkm`) | slots updated at train and inference time | activated product-key slots | reported as an episodic memory per context (abstract) | not established | no |
| "Sleep" (`behrouz2026sleep`) | **yes**, offline: distillation into a larger network plus RL "dreaming" | n/a | n/a | yes | no |

Consequences:

* **Removing the reset turns any L1 method into an L3 learner and gives it no protection** [HYP]. These methods
  control capacity only with a decay or forget gate (Titans' α_t, Miras' retention regulariser), and a decay
  gate forgets by design. A long-horizon CAM stream would overwrite older episodes at the rate the gate sets.
  Every paper evaluates within a single context: for example, NIAH beyond 2M tokens for Titans
  [EMP-src `behrouz2025titans`], and BABILong and in-context class-incremental learning for Hope
  [EMP-src `behrouz2025nested`]. None measures retention across contexts or restarts.
* **Even the description "learning at test time" is disputed.** An ICML 2026 analysis reduces a broad class of TTT
  layers with key-value binding to learned linear attention and reports behaviour that contradicts the
  memorisation reading [PR `liu2026tttlinearattn`]. The persistence argument above does not depend on how this
  dispute is settled.
* **The Nested-Learning case for continual learning is informal.** The argument (§7.1) is that knowledge
  forgotten in a fast block "is still stored" in slower blocks and "can circle back" through back-propagation to
  initial states. There is no bound, and slower blocks are overwritten too once enough data arrive [PR, read].
  The class-incremental experiments (CLINC, Banking, DBpedia) follow an in-context protocol (`InCA` baselines).
  The continual-translation experiment learns two languages sequentially in context; there ICL "almost relies on
  its pre-training" and Hope-3 "almost recovers" single-language performance [EMP-src]. Section 9.1 of the paper
  says that the lowest-frequency memory "is the most persistent memory of the model".
* **Benna & Fusi (`benna2016consolidation`) is the only multi-timescale model in this set with a capacity
  analysis.** Memories are stored in fast variables and transferred progressively to slower ones with
  bidirectional coupling. Capacity scales almost linearly in the number of synapses, against square-root scaling
  for simpler bounded synapses [THM-src]. Forgetting is power-law, not zero. If CAM adopts per-module update
  frequencies, this is the model to calibrate them against, not CMS.

## 3. Genuine parametric accumulation in LLMs: what works and what it costs

### 3.1 Self-editing (SEAL)

[PR not established: preprint `zweiger2025seal`, full text read; repository read at `6d9c9f9`]

* **Mechanism.** The model writes synthetic "implications" of a passage, or an ARC augmentation and
  hyperparameter spec. LoRA SFT applies them (inner loop). The edit-generation policy is trained with ReST-EM
  (outer loop); GRPO and PPO were unstable.
* **Result.** On no-context SQuAD with Qwen2.5-7B, accuracy was 47.0 % with SEAL edits, against 46.3 % with GPT-4.1
  synthetic data, 33.5 % when training on the raw passage and 32.7 % for the base model [EMP-src].
* **Persistence.** In the continual experiment each adapter is merged into the base (`merge_and_unload`), and the
  merged model becomes the base for the next edit [CODE
  `general-knowledge/src/continual/continual_self_edits.py:158-170,294@6d9c9f9`].
* **Forgetting.** The paper states that accuracy on earlier passages "gradually declines as the number of edits
  increases" (Fig. 6). There is no retention mechanism. Each reward evaluation costs 30–45 s, and every context
  needs a paired evaluation task [EMP-src].
* **Implication for CAM [HYP].** SEAL is a write-data generator (experience → training data). It is not a
  retention mechanism. It needs to be combined with a localised or projected write target (§3.3, §3.4).

### 3.2 What plain fine-tuning does to knowledge

* **LoRA.** LoRA learns less and forgets less than full fine-tuning. Full fine-tuning finds perturbations of
  10–100× higher rank [PR TMLR `biderman2024lora`]. LoRA sits on a learning–forgetting frontier; it gives no
  retention guarantee. CAM's backbone path is LoRA on q/v with r = 32 (per `cam_live/docs/MODEL_ARCHITECTURE.md`
  §0), so the same frontier applies [HYP].
* **Acquiring new facts needs diversity.** Facts become extractable only if they appear in many augmented forms
  [PP `allenzhu2023physics31`]. Synthetic continued pretraining (EntiGraph) is built on this [PP
  `yang2025entigraph`]. RAG beats unsupervised fine-tuning for both old and new knowledge [PP
  `ovadia2023ftvsrag`].
* **New facts learned by SFT have side effects.** They are learned more slowly than facts consistent with the
  model's knowledge. Once learned, they increase hallucination linearly [PR EMNLP 2024 `gekhman2024newknowledge`].
* **Some "forgetting" is task mis-inference, not erasure.** "Conjugate prompting" recovers capabilities lost in
  fine-tuning [PR ICLR 2024 `kotha2024implicitinference`]. Forgetting in continual instruction tuning grew with
  scale over the range studied, 1B–7B [PP `luo2023cfllm`].
* **On-policy data reduces forgetting.** Forgetting tracks KL(fine-tuned ‖ base) measured on the new task, and
  on-policy RL is biased toward KL-minimal solutions [PP `shenfeld2025rlrazor`]. SDFT, a demonstration-conditioned
  self-teacher with on-policy distillation, reports accumulating skills without regression [PP
  `shenfeld2026sdft`]. **Conflict:** in a third-party benchmark, SDFT sharply degraded stable-fact F1 and resisted
  updating outdated facts [PP `harrington2026whencl`]; see D-LITD-2.
* **Revisable knowledge breaks "never overwrite".** `harrington2026whencl` names the failure to update a changed
  fact "catastrophic memorizing". Prompting methods fit fast but overwrite stable knowledge. Context compression
  (Cartridges, In-Place TTT) preserves stable facts but hardly learns. Online RL (GRPO) adapts best to fact
  changes, but is fragile under noisy rewards [EMP-src]. Implication [HYP]: CAM needs two stores with different
  semantics. Evidence is append-only and immutable. Beliefs must be revisable, with provenance. This matches
  DIRECTIVE §11 and THEORY's C-THEORY-13 (retain evidence, revise predictions).

### 3.3 Localised writes into memory layers

The core result [PP `lin2025sparsememoryft`, full text read]:

* **Setup.** A 1.3B LM whose layer-12 FFN is replaced by a product-key memory: 1M slots, k = 32 per head, 4 heads,
  value dimension 1024.
* **Write rule.** Each step trains only the top t = 500 slots ranked by TF-IDF. "Term frequency" is access counts
  in the current batch; "document frequency" is access counts on background pretraining batches. Everything else
  is frozen. The method used SGD; Adam increased forgetting.
* **Result.** On a stream of 1000 TriviaQA facts, held-out NaturalQuestions F1 dropped 89 % with full fine-tuning,
  71 % with LoRA and 11 % with sparse memory finetuning, at the same level of new-knowledge acquisition. Task
  boundaries are not used.
* **Caveats.** Finetuning the memory layer naively, without the TF-IDF selection, still forgets catastrophically.
  Only fact learning at 1.3B was tested. No official code was found [EMP-src]
  [`repos_D.jsonl` facebookresearch/memory entry].
* **Replication and related evidence.**
  * A retrofitted Qwen-2.5-0.5B with KL-based slot selection "acquires new knowledge with minimal forgetting"
    (abstract only) [PP `goyal2026improvingsmf`].
  * Writing only into a native N-gram table changed base representations of math and code by 26 % / 15 %,
    against 64 % / 35 % for merged LoRA and 97 % / 39 % for shared LoRA. The table's drift plateaus after the
    first task. **But** acquisition is weaker, and stored tasks interfere with each other [PP `wu2026ngramdrift`].
  * The same paper states an exact relation: with a frozen head, each pairwise logit margin changes by the
    projection of representation drift onto the corresponding head-difference direction [THM-src, abstract].
  * Delta N-gram makes writes forward-only, into a sparse patch Δ over an immutable table T^0, so clearing Δ
    restores the base exactly. It kept 16/16 facts after a second write; online gradient writes kept 2–4/16. Over
    35,000 writes it changed later-task accuracy by about −0.3 to −0.5 pp, against −7.3 pp for gradient updates.
    **But** "format rows read by every example" grew to 4–12× their pretrained norm and caused 33 % general-input
    drift; zeroing eight such rows removed more than 98 % of that drift [PP `wu2026deltangram`].

### 3.4 Knowledge editing: exact local writes, and why they still collapse

* **ROME** writes one fact as a closed-form rank-one least-squares update of one MLP matrix. A key-covariance
  estimate serves as the protected statistic [PR `meng2022rome`].
* **MEMIT** batches thousands of edits across layers [PP `meng2023memit`].
* **Sequential edits collapse.**
  * The model becomes less editable, forgets earlier edits and loses downstream ability, first gradually and then
    abruptly [PR `gupta2024editingscale`].
  * A single edit can trigger collapse on hard cases, and perplexity is a cheap indicator of it [PR
    `yang2024butterfly`].
  * Side effects come from excessive weight change [PR `gu2024editingharms`].
  * Degradation tracks the norm growth of the edited matrices. Early stopping plus a Frobenius-norm constraint
    reaches 10,000 edits [PP `gupta2025lifelongediting`].
* **AlphaEdit projects each perturbation onto the left null space of the preserved keys K_0** (Δ′K_0 = 0), and
  adds edited keys to the protected set [PR ICLR 2025 `fang2025alphaedit`, full text read].
  * The guarantee is exact for the sampled K_0 (100,000 Wikipedia triples), up to the eigenvalue threshold that
    defines the numerical null space (1e-2).
  * For inputs that produce exactly those keys, the edited layer's outputs are unchanged, and therefore so is
    everything downstream.
  * It is an instance of what THEORY calls "layer-wise exact input-space constraints". It is not a first-order
    Jacobian projection (consistent with D-THEORY-1).
  * Capacity is d − rank(K_0 ∪ edited keys), so the protected subspace saturates [HYP; the saturation curve was not
    measured in the paper as far as I read].
* **Avoiding the shared weights instead.** GRACE gates by input proximity: a discrete codebook substitutes values
  only within deferral radii, so outputs outside all radii are exactly unchanged [PR `hartvigsen2023grace`]. WISE
  routes between frozen main memory and an editable side memory [PR `wang2024wise`]. Both trade generalisation for
  locality; WISE calls this an "impossible triangle".

## 4. Unconventional structures: which make learning additive or interference-free, and at what cost

A common core [HYP; elementary linear algebra, flagged for the theory team]:

* Take a linear readout y = W φ(x) over a fixed feature map. A write ΔW leaves stored item j unchanged exactly when
  ΔW φ(x_j) = 0.
* If m items are to have independently writable outputs, their feature vectors must be linearly independent, so
  m ≤ dim φ.
* Every structure below is a way to keep the writes in directions the stored items do not read, or to make
  dim φ grow. They differ in what the guarantee is conditional on.

| family | how writes avoid old items | guarantee and conditions | cost and failure | evidence |
|---|---|---|---|---|
| Sparse addressing: Kanerva SDM, SDMLP, fly model, DKVB, product-key memory, GRACE, k-WTA | each input reads and writes only k of N units/slots; overlap between unrelated inputs is small in high dimension | no theorem for learned addresses. Overlap probability falls exponentially with dimension for sparse codes [THM-src `ahmad2019dense`] | capacity ≈ slots × (1 − overlap). Needs a stable address space: SDMLP fails when trained jointly with its encoder, and needs a fixed embedding or pixels [PR `bricken2023sdmcl`]. Dead neurons, and stale momentum (SGD needed). An output bias or shared hub rows re-couple items | Split CIFAR-10 class-incremental: SDMLP 71 %, SDMLP+EWC 86 %, FlyModel 82 %, EWC 65 %, oracle 93 % [EMP-src `bricken2023sdmcl`]; FlyModel on MNIST-20 and CIFAR-100 [EMP-src `shen2023fly`]; LLM sparse slots (§3.3) |
| Label-indexed additive statistics: fly associative rule, class prototypes, C-FSCIL, HDC prototype learning | the update for class c touches only w_c (fly: active units → output c). A prototype is a running sum | exactly order-independent sums. Weights for other classes are exactly unchanged. Decisions can still change through competition among outputs | fixed or frozen features bound expressivity; capped-weight saturation; memory grows per class (C-FSCIL: one vector per class) | C-FSCIL: 423 novel classes on 1200 base classes with <1.6 % drop [EMP-src `hersche2022cfscil`]. The fly update is mathematically an analytic learner on a random sparse feature map, i.e. Architecture A/D with random features [HYP] |
| Quasi-orthogonal superposition and binding: HDC/VSA bundling and binding, superposition of models, tensor-product representations | items, or models bound to random keys, are summed. Crosstalk is noise with variance falling in dimension | TPR unbinding is exact iff role vectors are linearly independent [THM-src `smolensky1990tpr`], so dimension grows with items. Bundling and HRR are approximate | crosstalk grows with the number of items; a task or role key is needed at retrieval [PP `cheung2019superposition`] | the HDC survey's continual-learning claims are prototype accumulation on fixed encodings, plus citing weight superposition [PR `kleyko2023hdcsurvey2`, text searched]. **I found no HDC result that learns new nonlinear features without interference** |
| Exact null-space or orthogonal projection: AlphaEdit, HLOP (Hebbian), GPM/OWM (other teams) | the write is projected away from the span of protected inputs | exact on the protected inputs for a linear sublayer (AlphaEdit). HLOP learns the subspace with Hebbian/anti-Hebbian lateral circuits | protected subspace saturates; inputs not in the protected set are unprotected; numerical threshold | AlphaEdit: 2,000 sequential edits [PR]; HLOP: "nearly zero forgetting" in SNNs [PR `xiao2024hlop`, abstract] |
| Dense associative memory and attention over stored patterns (modern Hopfield) | patterns are stored and read by a sharp softmax; writing appends | capacity exponential in dimension with basins almost as large as classical Hopfield [THM-src `demircigil2017hugecapacity`]; one-step retrieval with exponentially small error [THM-src `ramsauer2021hopfield`, abstract] | storage and read cost grow linearly with the number of items, so it is episodic. Learned-pattern variants forget like any network | classical Hopfield: additive Hebbian storage, yet overload above the classical ~0.14N estimate (not re-read here) destroys all memories together [`hopfield1982`]. **Additive is not enough; capacity control is** |
| Structural growth with freezing: cascade-correlation, ART, supermasks, hypernetwork embeddings, DreamCoder, HOUDINI, function-preserving GradMax | new capacity is recruited; installed units are frozen or never deleted | cascade-correlation freezes input weights of installed units [PR proceedings, read]. Supermasks: a stored task's function is exactly retained given the fixed base and a correct mask choice. GradMax inserts units as an exact no-op | growth, plus a routing or selection problem. **Backfill:** cascade-correlation retrains its output layer on all data including new feature activations, which is exactly THEORY's C-THEORY-14 result that exact joint equivalence after feature growth needs the archive or a pre-declared reservoir | SupSup: correct mask among 2500 tasks often in one gradient step [PR]. DreamCoder grows a library under an MDL criterion and keeps all old primitives [PR PLDI 2021; CODE `dreamcoder/dreamcoder.py:668-700@cb0e63f`] |
| Multi-timescale synapses: Benna–Fusi; CMS as a weaker analogue | fast variables absorb, slow variables keep | near-linear capacity, power-law forgetting [THM-src] | graceful forgetting, not zero; random-pattern model | theory and simulations |
| Local learning rules: predictive coding, EqProp, Hebbian | change credit assignment, not what is shared | none | EqProp-trained RNNs "face catastrophic forgetting" and need sleep-like replay [PP `kubo2025eqpropsleep`]. Prospective configuration reduced interference only in a 2-task alternating FashionMNIST setting [PR `song2024prospective`, text read]. Lifelong PC claims rely on an executive gating module [PP `ororbia2019lifelongpc`] | **I found no evidence that a local rule by itself removes forgetting. Hebbian circuits matter as implementations of projection (HLOP)** |
| MDL and compression: prequential codes, library learning | compression decides what is a reusable abstraction | prequential code length = cumulative online log-loss | compute (DreamCoder compression; Stitch is 3–4 orders of magnitude faster [PR `bowers2023stitch`]) | MDL is a principled single metric that penalises forgetting and slow learning together [PR `blier2018mdl`; PP `bornschein2022prequentialmdl`] |
| Engineering analogues: persistent data structures, model version control, backward-compatible representations, regression-free updates, task arithmetic | immutable versions with structural sharing; weight deltas as first-class objects; per-sample negative-flip accounting | O(1) amortised space per update for persistent linked structures [THM-src `driscoll1986persistent`]; exact rollback by construction | storage; compatibility constraints limit new representations [PR `shen2020bct`] | Git-Theta [PP], positive-congruent training [PR], task vectors [PR]. Delta N-gram is this pattern inside an LLM (§3.3) |

Which ideas give genuine parametric accumulation, and which are context or episodic memory:

* **Genuine and cumulative:**
  * sparse-slot writes;
  * null-space-projected edits;
  * label-indexed additive heads over fixed features;
  * structural growth with frozen units;
  * re-solving from accumulated statistics (MEMIT-style batches, Architecture A).
* **Parametric but isolated (L2):** per-item adapters, masks, embeddings and codebooks. Retention is exact while
  routing is correct, and accumulation comes only through growth.
* **Context or episodic in practice:**
  * test-time fast weights with reset;
  * modern Hopfield and attention over appended patterns;
  * Voyager-style skill libraries;
  * prompt and context engineering;
  * Cartridges.

## 5. The 10 most decision-relevant findings for CAM

1. **Do not count TTT, Titans, ATLAS or Hope memory as CAM's parametric learning mechanism.**
   * These states reset per sequence, and all slow weights are frozen [EMP-src; CODE `neural_memory.py:605-607`].
   * If CAM keeps such a state across episodes, as with its own `PersistentStateChain` (which per
     MODEL_ARCHITECTURE is off by default), it inherits SGD-style overwriting with a decay gate and no protection
     [HYP].
   * Any adoption must pass DIRECTIVE §16 with the state serialised. It must also pass with the state reset; the
     difference between the two runs is what the state contributes [PLANNED].
2. **Nested Learning is a design vocabulary, not evidence of retention.** It has no theorem, its evaluations are
   in-context, and there is no official code (Google Research blog, 2025-11-07, links none; the
   `kmccleary3301/nested_learning` reproduction is unofficial). The authors' 2026 follow-up adds offline
   consolidation with replay and network growth [PR/PP]. If CAM wants per-module update frequencies, calibrate them
   against Benna–Fusi capacity theory [THM-src] and test them empirically.
3. **The best-supported LLM write target is a sparsely addressed memory with "novel relative to protected usage"
   slot selection** [PP `lin2025sparsememoryft`, `goyal2026improvingsmf`; convergent PR results: SDM, fly, DKVB,
   GRACE]. Proposed decisive CPU-scale experiment [PLANNED]:
   * Put a product-key memory in a small transformer or in CAM's experiential core.
   * Compare TF-IDF and KL slot selection against LoRA, full fine-tuning and a plain memory layer.
   * Use matched acquisition; report the full R[t,i] matrix, worst-task forgetting and the restart test.
4. **Sparse writes still interfere through shared paths.** Rows or units read by every input, output biases,
   softmax normalisation and drift of the address encoder all re-couple items [PP `wu2026deltangram`; PR
   `bricken2023sdmcl`; PR `li2022ebmcl`]. A retention invariant for a sparse store must name these paths and
   freeze, version or exclude them (DIRECTIVE §7 asks for exactly this) [HYP].
5. **Prefer re-solving from accumulated statistics, or null-space-projected writes, over chains of independent
   local edits.** Sequential exact edits collapse [PR]. Batched closed-form writes and null-space projection hold
   for thousands of edits [PR/PP]. The saturation of the protected subspace, d − rank, is the quantity to monitor
   [HYP]. This links Architecture C to Architecture A.
6. **SEAL-style self-generated training data is worth testing as CAM's experience → training-data converter. It
   is not a retention mechanism** [PP `zweiger2025seal`, forgetting in its Fig. 6]. Parametric fact acquisition
   needs diversified restatements [PP]. Plain SFT on new facts is slow and increases hallucination [PR]. CAM must
   therefore compare any parametric write against a matched retrieval baseline, and measure calibration as well as
   accuracy [HYP].
7. **Additive learners need a stable input space.** SDMLP works only on a fixed embedding [PR]. The fly model uses
   a fixed random expansion [PR], and C-FSCIL a frozen extractor [PR]. For CAM this means any additive head must
   sit on a frozen or versioned encoder, with backward-compatibility training [PR `shen2020bct`] or archived
   backfill (THEORY C-THEORY-14) when the encoder changes. Cascade-correlation showed the same coupling in 1990.
8. **Knowledge that can change needs overwrite semantics.** "Never overwrite" is wrong for revisable beliefs
   (`harrington2026whencl`: catastrophic memorizing; THEORY C-THEORY-13). Recommended split [HYP]:
   * an immutable, append-only evidence log;
   * revisable beliefs written through a reversible patch (Delta N-gram pattern: immutable base plus sparse Δ);
   * a commit gate on every write: perplexity or general-health check [PR `yang2024butterfly`], per-sample
     negative flips [PR `yan2021pct`], and new-task KL to the pre-update policy [PP `shenfeld2025rlrazor`].
9. **Local or biologically plausible learning rules (PC, EqProp, Hebbian) are not a route to zero forgetting.**
   EqProp forgets [PP]. PC evidence is small-scale and uses alternating tasks [PR]. Hebbian circuits are useful
   only to implement a projection [PR `xiao2024hlop`]. Recommend deprioritising these as a primary architecture
   direction [HYP].
10. **Use prequential MDL (cumulative online log-loss) as a global headline metric beside R[t,i].** It is
    principled, penalises forgetting and slow learning together, and avoids "forgetting" scoring on revisable
    targets when it is computed against the actual stream [PR `blier2018mdl`, PP `bornschein2022prequentialmdl`].
    For compositional accumulation, DreamCoder, Stitch and LILO show MDL-governed library growth that never
    deletes old abstractions: a concrete template for a mechanism library (Architecture G) [PR].

## 6. Open questions (also appended to `kb/open_questions.md`)

* Q-LITD-1: Do TTT-E2E or Titans memories retain anything useful across documents if the reset is removed, and how
  fast does the forget gate erase it? No paper measures this. [PLANNED experiment: no-reset ablation on a
  recurring-task stream.]
* Q-LITD-2: What is the slot-capacity curve of sparse memory finetuning? Forgetting as a function of the number of
  facts written relative to the pool size and top-t, beyond 1000 facts; how hub slots behave over 10^4–10^5
  writes.
* Q-LITD-3: Can the address encoder of a sparse store keep learning without invalidating stored values? SDMLP
  failed when trained jointly with its encoder. Options: backward-compatible training, versioned addresses,
  re-keying from an archive.
* Q-LITD-4: Is there any HDC/VSA result that learns new nonlinear features, not just prototypes on fixed codes,
  without interference? I found none.
* Q-LITD-5: What is the protected-subspace saturation rate of AlphaEdit-style projection for a CAM-sized core, and
  what is the right policy when it saturates (allocate new capacity vs relax the threshold)?
* Q-LITD-6: Does the official Nested Learning / Hope implementation persist the lowest-frequency CMS level across
  documents at deployment? This is unspecified in the paper, and no official code was found.
* Disagreements recorded in `kb/disagreements.md`:
  * D-LITD-1: Nested Learning's continual-learning claim.
  * D-LITD-2: SDFT accumulates skills without regression (its authors) vs degrades stable knowledge (Harrington et
    al.); the question is which regime variable decides.
  * D-LITD-3: TTT as memorisation vs as linear attention.
  * D-LITD-4: venue errors in the awesome list.

## 7. What I could not do or verify

* **Not executed.** No repository was run. Titans and Nested-Learning reproductions need torch ≥ 2.8 / 2.9 and
  extra packages that are not in the CLR venv (no pip installs allowed). SEAL needs a 7B model on GPUs. SDMLP needs
  dataset and embedding preparation. All are marked `reproduced: false`.
* **Official code.** I found none for Titans, Nested Learning/Hope or ATLAS. GitHub search, the Google Research
  blog and the arXiv pages list none. Sparse memory finetuning (Lin et al.) also has no official code; only an
  unofficial reimplementation exists. Unofficial repositories are flagged as such.
* **Published versions of some preprints were not checked.** These include Titans, SEAL, TTT layers, MEMIT
  (ICLR 2023 per common citation), Ramsauer (ICLR 2021), Voyager and others. They are recorded as preprints, with
  the venue left unverified.
* **Abstract-only entries.** For many 2026 papers (FwPKM, Improving SMF, Doc-to-LoRA, Sleep, Memory Caching,
  TTT-as-linear-attention, CL-Bench) I read only the abstract. Their records say so.
* **Classics.** Kanerva (1988) is a book. I verified title, author, year and publisher through a 1990 review record
  (Crossref), but did not read it. For Hopfield (1982), ART (1987), NEAT, Smolensky and Driscoll I verified
  metadata only; capacity and stability statements about them are classical results marked "not re-read".
* **"Fly-inspired CL (Shen et al. 2023)"** resolves to Shen, Dasgupta, Navlakha, *Neural Computation* 35(11), 2023
  (DOI 10.1162/neco_a_01615). The arXiv version has a different title ("Algorithmic insights on continual learning
  from fruit flies", 2107.07617). I read the arXiv HTML.
* **"When Does Continual Learning Require Learning?"** was found: arXiv 2607.07847 (Harrington et al., July 2026,
  preprint), with code at `anneharrington/studying-cl@2791c5c`.
* **Venue errors in the discovery list.** `yyy24601/awesome-continual-learning@4c46665` gives different venues
  than the arXiv records for hypernetwork CL (ICLR 2019 vs 2020) and Lifelong Neural Predictive Coding (NeurIPS
  2022, not confirmed). I did not use its venues. The list also misses Titans, Nested Learning, SEAL and
  memory-layer finetuning.
* **Semantic Scholar** rate-limited all but one citation query (HTTP 429). I did the forward-citation traversal
  with OpenAlex instead (for Nested Learning and sparse memory finetuning) and with one successful Semantic Scholar
  call (SDM continual learner).
