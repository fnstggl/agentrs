# Team B synthesis: learned cumulative-learning operators (DIRECTIVE Part 7 §13 Family 4)

Team B, 2026-12-10. **Question:** can the update rule itself be designed or meta-learned to keep historical
knowledge while acquiring new capabilities? And does such a learned operator **transfer** to experience streams it was
not meta-trained on?

**Sources.** Primary sources were read in full text, appendices included, and the official code was checked where it
exists. Three reading passes covered:
- meta-continual learning: OML, ANML, La-MAML, MER, sparse-MAML, OSAKA / C-MAML, and the Frati 2023 follow-up;
- learned optimizers: VeLO, Metz 2019 / 2020, Wichrowska 2017, VSML, Celo, μLO, PES, STAR, OPEN;
- plasticity rules and in-context continual learners: differentiable plasticity, Backpropamine, Najarro & Risi, ACL
  (Irie et al.), Lee et al. 2023 / SB-MCL 2024, CaMeLS, GPICL.

Source tags: **[FT]** checked in full text, **[C]** checked in code, **[abs]** abstract only. Numbers are as the papers
report them; I did not re-run them. This file builds on `lit/D_llm_ttl_unconventional.md` and on
`kb/papers_D.jsonl` (rows for OML, ANML and Backpropamine) and corrects them where the stronger evidence differs (§5).

---

## 1. Where a "learned learning rule" can put what it learns

The literature mixes four very different objects under the name "meta-learned continual learning". The first thing
to settle for Family 4 is which one is meant, because they fail in different ways.

| class | learned once, then frozen | changes at deployment | where retention lives | examples |
|---|---|---|---|---|
| **L1 per-episode fast state** | slow weights, plasticity coefficients, the update network | a fast state that is **reset** every episode (Hebbian trace, SRWM W_t, KV cache, posterior (μ, Λ)) | inside one episode only | differentiable plasticity, Backpropamine, Najarro & Risi, ACL, Lee 2023, SB-MCL, GPICL |
| **L2 meta-learned representation + hand-designed online rule** | the encoder (RLN) and a gating network | a linear head, by SGD / Adam | frozen features (+ sparse gating) | OML, ANML |
| **L3 learned per-parameter optimizer on persistent weights** | the rule φ (a small per-parameter MLP / LSTM) | **all** weights, through the learned rule | whatever φ does with its per-parameter state | VeLO, Metz 2019 / 2020, Wichrowska, Celo, μLO, VSML (synapse LSTMs), Vuorio 2018, OPEN |
| **L4 "meta-learning" on the stream itself** | nothing transferable | weights, per-parameter learning rates or masks, plus a raw buffer | replay (+ gradient alignment) | MER, La-MAML, sparse-La-MAML, C-MAML |

**Family 4 as the directive states it** ("train learned update operators across diverse experience streams and test
transfer to streams not encountered during their training") is class **L3**, or **L1** if the fast state were never
reset.
- **L2** meta-learns a representation, not an operator. Its deployment rule is plain SGD or Adam.
- **L4** learns nothing that leaves the stream.

**Consequence: no row of the table meets all three requirements.** Only L3, and CaMeLS (§2.6), change persistent
weights with a learned rule. No L3 paper has a retention objective. Every L1 paper resets its state.

---

## 2. Key papers: the eleven questions (Part 7 §6), compressed

Q1 problem solved · Q2 persistent information · Q3 enabling assumptions · Q4 information at inference · Q5 does the
representation learn · Q6 growth · Q7 protection · Q8 forward transfer · Q9 restart · Q10 scale · Q11 why it cannot
already solve our objective.

**Our objective, for Q11:** a network that keeps learning new nonlinear features from a long stream; keeps old
capabilities on unseen inputs without unbounded memory; and carries its learning rule to stream families it was not
meta-trained on.

**Meta-train → meta-test** is stated exactly, with an **OOD distance** grade:
- 0 = same distribution;
- 1 = held-out classes of the same dataset;
- 2 = longer streams of the same kind;
- 3 = another dataset of the same modality and format;
- 4 = another task structure or modality.

### 2.1 OML (Javed & White, NeurIPS 2019) — L2 [FT][C]

- **Rule.** f = g_W(φ_θ(x)).
  - Inner loop: online SGD on the head W, along a correlated trajectory of 15 single-sample steps (3 classes × 5).
  - Outer loop: θ and W₀ are trained against the loss on trajectory + "remember" samples.
  - Meta-training: 700k outer steps.
  - Deployment: only W learns, single pass. The current code uses Adam and re-initialises the head.
- **Meta-train → meta-test.**
  - Omniglot classes 481-962 for trajectories and 0-480 for the remember set → up to 200 held-out classes (3,000
    steps).
  - Sine: 400 → 500 functions, and **the input carries a one-hot function id**.
  - **OOD distance:** 1, plus 2 in length (15 inner steps → 3,000 deployment steps).
- **Eleven questions.**
  - Q1: few-shot class-incremental learning of a linear head on frozen features, in-domain.
  - Q2: frozen RLN + head.
  - Q3: meta-training data resemble deployment data; the head is reset.
  - Q4: no task id.
  - Q5: **no**.
  - Q6: no (the 1000-way head is preallocated).
  - Q7: sparse features make head updates local; not exact.
  - Q8: the gain comes from meta-training, not from the stream.
  - Q9: yes.
  - Q10: no (≤ 6 conv layers, ≤ 3k steps).
  - Q11: no feature learning at deployment, and it collapses out of family:
    - on Split-MNIST its public checkpoint gets 24.9-34.2 % (5-task class-incremental) vs SGD 19.5 % (Irie et al.);
    - CASIA → Omniglot error 0.445 vs SB-MCL 0.023;
    - CASIA error 0.015 → 0.564 from 10 to 500 tasks.
- **Fragility of the result.**
  - The original meta-gradient was effectively first order (`create_graph` missing, mrcl issue #15) [abs/web].
  - The released code's head differs from the paper.

### 2.2 ANML (Beaulieu et al., ECAI 2020) — L2 [FT][C]

- **Rule.** A neuromodulatory (NM) conv net outputs a sigmoid gate on the 2,304 last-conv features of the prediction
  network.
  - Inner loop: 20 SGD steps on one class.
  - Outer loop: on trajectory + a remember set of 64.
  - Deployment: only the final FC learns; the NM net is frozen.
- **Meta-train → meta-test.** 963 Omniglot classes → 600 held-out classes, 9,000 single-pass steps. **OOD distance:**
  1, plus 2 in length (450× the inner loop).
- **Numbers.** 63.8 % after 600 classes vs OML 18.2 % and an i.i.d. oracle of 71 %.
- **Eleven questions.** As OML, with Q7 = learned input-dependent gating (5.9 % of units active), which makes
  plasticity sparse and context dependent.
- **Decisive follow-up (Frati et al. 2023) [FT].**
  - Removing the NM network changes nothing (67.6 vs 67.0).
  - Removing the head reset ("zapping") drops ANML to 41.5 %.
  - i.i.d. pretraining + zapping alone reaches 56.4 %.
  - Conclusion: most of the "learned to continually learn" gain is the head-reset trick on frozen features, not the
    meta-learned neuromodulation.
- **Code [C].** The meta-test re-initialises the whole final FC. Its learning-rate sweep with `--test` is scored on
  held-out test images, i.e. model selection on the test split.

### 2.3 La-MAML (Gupta et al., NeurIPS 2020) — L4 [FT][C]

- **Rule.** Online, with no separate meta-training. On each incoming batch:
  - k = 5-10 inner SGD steps with **per-parameter learning rates α**;
  - the meta-loss is on the batch + replay;
  - α is learned by its hypergradient (∝ the alignment between the meta-gradient and the trajectory gradients);
  - the weights are updated with max(0, α).
- **Meta-train → meta-test.** The stream is both. **OOD distance:** n/a.
  - MNIST rotations / permutations: 20 tasks, buffer 200.
  - CIFAR-100 / TinyImageNet: 20 / 40 five-way tasks, buffer 200 / 400, **task id used** at training and test
    (masked logits in code [C]).
- **Numbers.** CIFAR-100 multi-pass 70.1 vs ER 59.7 vs an i.i.d. upper bound of 85.6.
- **Failure.** Class-incremental streaming Split-CIFAR-10 at buffer 200: 22.1 % (below MER and GEM, per the
  sparse-MAML paper).
- **Eleven questions.**
  - Q2: θ, α and a raw buffer. The buffer is not in `state_dict` [C], so it does not survive a restart as released.
  - Q5: yes.
  - Q7: replay + alignment + α ≥ 0.
  - Q11: nothing transferable is learned; it needs replay and, on images, the task id.

### 2.4 MER (Riemer et al., ICLR 2019) — L4 [FT][C]

- **Rule.** For each incoming example, s batches of (current example + k − 1 reservoir samples):
  - k sequential batch-size-1 SGD steps per batch;
  - a Reptile interpolation within each batch (β) and across batches (γ).
  - Its first-order expansion is ΣL − α Σ ∂L_i·∂L_j (it rewards aligned gradients).
- **Data.** MNIST rotations / permutations and Many Permutations; Omniglot needs task heads. **OOD distance:** n/a.
- **Numbers.** Rotations at buffer 5120 / 500 / 200: MER 89.6 / 82.1 / 77.4 vs ER 87.8 / 77.8 / 70.7.
- **Cost.** The best configurations use up to about 1,000 batch-size-1 steps per incoming example. No compute-matched
  ER was reported.
- **Follow-ups.**
  - DER (Buzzega 2020) [FT]: on MNIST-360, MER ≤ ER at every buffer size (200: 48.6 vs 49.3; 1000: 70.9 vs 75.2), and
    MER takes about 300 h vs 2.5 h on Seq-CIFAR-10.
  - Abbes et al. 2025 (lab claim C-B-5) find cheap Reptile-every-500-steps on top of replay useful in LLM continual
    pre-training.
- **Q11.** A replay method. Its "learning to learn" is a gradient-alignment regulariser estimated on the buffer.

### 2.5 Sparse-MAML (von Oswald et al., NeurIPS 2021) — L2 / L4 [FT]

- **Rule.** A learned **binary plasticity mask** m: the inner step is φ ← φ − α 1[m ≥ 0] ∘ ∇L. m is learned
  first-order with a straight-through estimator.
- **Results.**
  - Few-shot, cross-dataset (miniImageNet → CUB / Cars, OOD distance 3): +7-9 points over MAML.
  - Continual, online only: sparse-La-MAML beats ER at equal buffer on Split-CIFAR-10 (27.9 vs 19.8 at 200).
  - OSAKA: C-MAML with **no learned learning rate** already gets 92.0 / 85.3 vs sparse 94.2 / 86.3.
- **Q11.**
  - The mask is tied to one network's parameters, so it cannot transfer to another architecture.
  - The cross-dataset transfer is for one-shot adaptation, not for retention over a stream.
  - The authors say the estimator is unsuitable for long inner loops.

### 2.6 OSAKA / Continual-MAML (Caccia et al., NeurIPS 2020) — L4 with a pretrained init [FT][C]

- **Rule.** Fast weights adapt from slow weights φ. A loss jump signals a shift; when one is detected, φ is updated
  on buffered data, with a learning rate modulated by the loss.
- **This is the only system in this survey whose whole representation keeps learning at deployment across genuinely
  different datasets:** pretraining on Omniglot, then a stream mixing Omniglot / MNIST / FashionMNIST (OOD distance 3).
- **Two caveats.**
  - Labels are re-drawn at every switch, so "retention" means fast re-adaptation, not stored class knowledge.
  - Frozen-feature ANIL loses 36-45 points on the new datasets (58.7 / 49.7 vs 95.1 on Omniglot). This is direct
    evidence that **frozen meta-learned features do not cross datasets**.
- **Q7.** None explicit.
- **Q11.** No retention mechanism.

### 2.7 VeLO (Metz et al. 2022) and the learned-optimizer line — L3 [FT][C]

- **Rule.**
  - A per-tensor LSTM mixes 256 banks of per-parameter MLP weights (2 × 4 hidden units, 30 inputs).
  - Inputs: g, p, 3 momenta, rms, m/√rms, Adafactor factors, **every one RMS-normalised over the tensor**.
  - Step: Δp = c_lr · d · exp(0.001 m) · 0.001 · RMS(p) [C].
  - Tensor-level inputs: progress t/T and loss EMAs.
- **Meta-gradient.** Full-run antithetic ES with sign-of-difference.
- **Meta-training.** About 4,000 TPU-months, on a parametric family of MLPs, CNNs, ResNets, ViTs, LMs and VAEs, with
  horizons 200-200K.
- **Meta-test (OOD distance 0-4).**
  - In-distribution: beats tuned optimizers.
  - Larger models: worse than Adafactor at 8B.
  - ViT-L / H: falls behind.
  - RL: fails (ES never gets past standing still).
  - Beyond 200K steps: worse in absolute loss.
  - **Continued training past T is the worst method in 52 % of tasks**, and an Adam-trained start gives a loss spike.
- **Q7.** None: the meta-objective is single-task final loss from a random start.
- **Q11.** Its schedule is tied to T and it has no retention term. Its own continuation failure is exactly the
  non-stationary case.
- **Related papers [FT].**
  - **Metz 2020:** held-out tasks from the same TaskSet distribution show a 46 % gap in mean normalised loss; it
    diverges when training itself beyond its 10K-step horizon.
  - **Wichrowska 2017:** meta-trained on toy functions with no neural nets; transfers to MNIST nets; stalls on
    ImageNet after 10-20K steps.
  - **Metz 2019:** meta-gradients through long unrolls explode; short truncations bias them (they lowered Adam's
    learning rate away from the optimum); ES + reparameterisation fixes it.
  - **Celo 2025:** 4 small tasks, < 24 GPU-hours, transfers to 17 VeLOdrome tasks at the same horizon.
    Reparameterisation augmentation is the biggest lever, and a scheduler fed only task-agnostic features generalises
    best.
  - **μLO:** μP-parameterised learned optimizers extend to 8K width and 25× horizon; ordinary ones diverge.
- **Rule of thumb, consistent across all of them:** *a learned rule generalises along exactly the axes to which its
  inputs are invariant.*

### 2.8 VSML (Kirsch & Schmidhuber, NeurIPS 2021) — L3 without gradients [FT]

- **Rule.** Every synapse is a tiny LSTM (16-dim state) sharing about 2.4k meta-parameters across about 257k state
  variables, with forward and backward messages.
- **Meta-train → meta-test.** Meta-trained with ES (population 1,024) on MNIST or subsets of {MNIST, Fashion, EMNIST,
  KMNIST}, tested on the excluded dataset and on unseen class counts and sizes. **OOD distance 3: the strongest
  cross-dataset transfer of a learned learning rule in this survey.**
- **But:**
  - the from-scratch rule is a **single layer**, so it learns no nonlinear features;
  - it is meta-trained on 500-example trajectories, and plain SGD overtakes it by about 12k examples (short-horizon
    bias);
  - its retention was never tested.
- **Lesson.** Heavy sharing (|meta-params| ≪ |state|) is what makes a learned rule portable.

### 2.9 Differentiable plasticity / Backpropamine / Najarro & Risi — L1 [FT][C]

- **Rules.**
  - Plasticity: x_j = tanh(Σ (w_ij + α_ij Hebb_ij) x_i), with Hebb_ij ← η x_i x_j + (1 − η) Hebb_ij.
  - Backpropamine: Hebb ← Clip(Hebb + M(t) E_ij), with an eligibility trace E and a network-emitted modulator M.
  - Najarro & Risi: Δw = η(A o_i o_j + B o_i + C o_j + D), 5 evolved coefficients per synapse, weights re-randomised
    every episode.
- **Meta-train → meta-test.**
  - Same task distribution, or held-out classes (OOD distance 0-1).
  - Najarro & Risi's "generalisation to morphology change" is one held-out damaged leg at about 43 % of seen
    performance, best run.
  - Backpropamine's PTB gain: 1-1.8 perplexity points.
- **Q2 / Q9.** Nothing persists: the traces and weights are reset each episode.
- **Q11.** Within-episode associative memory, with no retention across episodes.
- Kept here because they are the biological template for *where* a learned rule could act (local, gated,
  eligibility-trace based).

### 2.10 ACL — Automating Continual Learning (Irie, Csordás, Schmidhuber; TMLR 2025) — L1 [FT]

- **Rule.** A self-referential weight matrix W_t = W_{t−1} + σ(β_t)(v_t − v̄_t) ⊗ φ(k_t) (a delta rule), meta-trained
  by gradient descent on an explicit continual-learning objective: −log p(A | W_A) − log p(B | W_AB) − log p(A | W_AB).
- **Meta-train → meta-test.** Omniglot + Mini-ImageNet, 2-task, 5-way, 15-shot sequences → Split-MNIST (OOD distance
  3).
  - **Out of the box:** domain-incremental 72.2 (≈ LwF 71.0; EWC 58.9; SI 64.8).
  - **After meta-finetuning on 5-task Omniglot, with checkpoints chosen on an MNIST validation split:** 84.5
    domain-incremental, 84.3 class-incremental over 5 tasks (EWC 19.8).
  - **Replay with 1.1k images reaches 95.2 / 90.8**, but was excluded from the comparison.
  - The hand-crafted baselines were trained on full MNIST for 4 epochs while ACL sees 15 shots per class, so the
    budgets are not comparable.
- **Length failures.**
  - Split-Omniglot 92.3 / 82.0 / 67.6 for 5 / 10 / 20 tasks.
  - With 4 tasks (one more than meta-trained), later tasks ≈ 30 %.
  - Trained with 5 shots and tested with 15: 74.6 → 65.5.
- **Q5.** No: the CNN is frozen and the fast weights are per sequence. Q9: W_t is reset.
- **Q11.** Retention degrades past meta-training length. Its own best "beats hand-crafted" result needs target-domain
  checkpoint selection. **This is the strongest positive cross-family evidence for a meta-learned continual learner,
  and it is weak.**

### 2.11 Lee et al. 2023 (CL as sequence modelling) and SB-MCL (Lee et al., ICML 2024) — L1 [FT]

- **Lee 2023.** Transformers as continual learners, meta-trained on disjoint classes of the same dataset with the
  same episode length.
- **SB-MCL.**
  - A meta-learned encoder maps (x_t, y_t) to (ẑ_t, P_t).
  - The update is the **exact Gaussian sequential-Bayes rule**: Λ_t = Λ_{t−1} + P_t, μ_t = Λ_t⁻¹(Λ_{t−1} μ_{t−1} +
    P_t ẑ_t). It is order-invariant and equal to the batch posterior.
- **Length test (meta-trained at 10 tasks).** CASIA error vs number of tasks:

  | tasks | 10 | 50 | 100 | 500 |
  |---|---|---|---|---|
  | SB-MCL | .002 | .007 | .012 | .036 |
  | Transformer | .004 | .804 | .903 | .980 |
  | OML (500 tasks only) | | | | .564 |

- **Cross-dataset.** CASIA → Omniglot (OOD distance 3, handwriting → handwriting).
- **Q5.** No. **Q6.** GeMCL's per-class statistics grow with classes.
- **Q11.** The length robustness comes from the **hand-designed exchangeable update**, not from anything meta-learned.
  The representation is frozen.

### 2.12 CaMeLS (Hu et al., EMNLP 2023) — L3-like, on persistent LM weights [FT]

- **Rule.** A meta-learned token-weighting network w_φ (DistilGPT-2 + MLP) reweights the next-token loss for online
  Adam fine-tuning of a base LM. It is meta-trained through 6 inner steps on a QA-tuned DistilGPT-2 proxy, with a
  locality KL term.
- **Meta-test.**
  - Larger base models (up to GPT-J 6B, about 70× the proxy).
  - Other QA datasets (all 9 train / test pairs, GPT-2 XL).
  - **OOD distance 3** in data, plus a large model-size shift.
- **Q2.** The weights: the base LM is persistently updated.
- **Q7.** None. Unrelated-QA accuracy degrades for every method.
- **Q11.**
  - What transfers is a data-salience function (which tokens deserve gradient), not a retention rule.
  - Streams ≤ 3k documents.
  - Base models are first QA-tuned on the target data.
- **This is the only persistent-weight learned rule in the survey with a real cross-dataset transfer, and what it
  learned is a rule over *data*, not over parameters.**

### 2.13 Learned optimizers aimed at continual learning [FT partial]

- **Vuorio et al. 2018.** An MLP predicts per-parameter updates and is meta-trained on current + past-task loss.
  - Shuffled MNIST 95.5 = tuned SGD.
  - Disjoint MNIST 82.3 vs IMM 94.1.
  - Weaker than hand-designed methods.
- **Vettoruzzo & Vanschoren 2024.** A transformer meta-optimiser for one classifier, with importance-score inputs and
  a task embedding; meta-trained on the stream. No cross-family test.
- **OPEN (Goldie et al., NeurIPS 2024).** A learned optimizer for non-stationary RL, with inputs including training
  proportion and neuron dormancy. It generalises better than Adam to new gridworlds. It targets plasticity, not
  retention.
- **No paper found shows a learned optimizer that is meta-trained on one stream family, protects old capabilities,
  and transfers to a different family.** The tests we run here (§6) therefore have no direct precedent.

---

## 3. Synthesis: what the papers say together

### 3.1 Every positive "meta-learned continual learning" result has one of three sources, none of which is a learned operator

1. **Frozen features plus a reset head** (OML, ANML).
   - Frati et al. remove ANML's meta-learned neuromodulation with no loss.
   - Head reset plus i.i.d. pretraining recovers most of the gain.
   - OSAKA and Irie et al. show these features do not cross datasets.
2. **Replay** (MER, La-MAML, sparse-La-MAML).
   - The learned part (Reptile alignment, per-parameter learning rates, masks) is a regulariser estimated on stored
     data.
   - At matched compute it ties or loses to plain ER (DER on MNIST-360).
3. **An exact, hand-designed sufficient-statistics update** (SB-MCL).
   - Length robustness comes from exchangeability.
   - Only the encoder is learned, and it is frozen at deployment.
   - This is the lab's own established result in another form: an exact cumulative head over fixed features
     (FRONTIER §1).

The one cross-family transfer of a *learned rule* with any strength (VSML, ACL, CaMeLS):
- **VSML:** learns no features.
- **ACL:** resets its state and degrades past training length.
- **CaMeLS:** learns a rule over *data salience*, not over parameters.

### 3.2 Why a learned per-parameter operator should transfer *optimisation* but not *retention*

The learned-optimizer literature gives a sharp rule: **a learned rule generalises along exactly the axes its inputs
are invariant to.**
- Normalising per tensor makes it scale-invariant (VeLO, Celo).
- μP makes it width-invariant.
- Leaving horizon features out, or randomising them, makes it horizon-robust.
- Failures occur exactly where an input's distribution moves:
  - t/T past the trained horizon (VeLO, Metz 2020, VSML);
  - a new modality (VeLO in RL);
  - a new kind of non-stationarity (VeLO's own continuation test).

**For retention, the relevant inputs are statistics of the past.** These are importance, the deviation from an
anchor and the age of consolidation. Their joint distribution depends on the stream family's *interference geometry*:
- permutations give near-orthogonal tasks in input space and nearly identical first-layer statistics at every switch;
- rotations give graded overlap with shared useful features;
- class-incremental streams add new output units whose logits must not dominate.

A retention policy tuned to one geometry encodes that geometry's best trade-off (how hard to pull, which weights to
gate). **We therefore expect "how to step" to transfer and "how much to protect" to be family-specific** unless the
features expose the geometry, for example gradient-alignment features between the current gradient and the
consolidated importance.

### 3.3 The information bound on archive-free learned operators

A per-parameter operator decides each update from the current gradient plus its persistent state S. **Whatever it
"knows" about old tasks is a function of S.**
- With diagonal state, which is EWC / SI / LCO's (anchor, importance, accumulator; 12 B / parameter), the
  best the operator can do is a learned function of diagonal second-order information.
  - Old-task loss on **unseen** old inputs is not identified by S whenever old and new tasks share parameters with
    off-diagonal curvature.
  - This is the lab's F-R-1 and its protected-rank counting theorem in another form: protecting samples or diagonal
    statistics is not protecting a function.
- **Meta-learning can choose the best function of S for the meta-training distribution. It cannot add information
  S does not hold.**
- Replay with the same bytes holds 1,200 raw MNIST images for a 784-100-10 MLP. Those images identify old-task loss
  far better than a diagonal Fisher (FRONTIER: "memory beats our candidates at equal memory").

**This predicts H-LO2:** any archive-free learned per-parameter operator loses to equal-bytes replay, and Family 4's
real lever is a learned rule **over a memory** — what to store, what to replay, how to mix gradients, how to weight
data (the CaMeLS direction) — not over parameters alone.

### 3.4 What happens if the mechanisms are combined

| combination | prediction | test |
|---|---|---|
| VeLO-style normalised per-parameter rule + EWC / SI statistics as inputs (our LCO) | at best rediscovers a tuned EWC / SI with a better step size; transfers across width / scale (normalised inputs); family-specific protection; loses to equal-bytes replay | §6 (run now) |
| SB-MCL exact update + an encoder that keeps learning | the exact update is exact only for a fixed encoder; once the encoder moves, the statistics must be *transported* (team RD's H-B2: exact iff new features are linear in tracked ones on the data support) | a **learned operator for the encoder** that minimises transport error, i.e. keeps the new encoder linearly predictable from the old on the data seen. Family 4 × RQ-B: the operator's objective is "stay transportable", which a per-parameter rule *can* see through its own state (feature-drift statistics) |
| ANML gating + a learned per-parameter operator | gating gives sparse, input-dependent plasticity (the only part of ANML that was not removable is the head reset; gating was), so expect little | skip |
| CaMeLS data weighting + replay (a learned write / replay policy) | the information bound favours learning over data; CaMeLS shows rules over data salience transfer across datasets and model sizes | B2 candidate: meta-learn a replay *write / sample* policy from scale-free per-example features (loss, margin, gradient norm, age, class balance) and test it out of family against reservoir and class-balanced replay at equal bytes |
| OSAKA shift detection + LCO consolidation | removes the given task boundaries (all of our runs assume them, as EWC / SI do) | later |
| ACL-style in-context continual learner without reset, i.e. state carried across episodes | the documented length failure (5 → 20 tasks: 92 → 68 %) says the fast state saturates; it needs either exchangeable updates (SB-MCL) or growth | not on 1 CPU |

### 3.5 Contradicting evidence we take seriously

- **GPICL (Kirsch et al. 2022):** state size, not parameter count, predicts in-context learning ability. ACL beats
  EWC / SI / LwF out of family at equal shots.
  - If this is right, the learned operator's capacity should live in a large state, not in a 45-parameter
    per-weight rule.
  - Our L3 test is the cheap end of Family 4. A negative result for it does not refute L1-style learned learners with
    large states. It only says that they would have to beat replay where L1 has not yet done so: ACL's 84.5 vs a
    1.1k-image replay at 95.2.
- **VSML:** the cross-dataset transfer of a learned rule is possible when the rule is heavily shared and its inputs
  are generic. Learning a *rule* is not hopeless.
- **The problem is the objective:** no transferable rule has ever been meta-trained for retention.

---

## 4. Practical lessons we adopted (1 CPU, ≤ 45 CPU-min of meta-training)

- **Antithetic full-stream ES.** Each pair shares stream, net init and batches. Fitness differences are normalised by
  their mean |·|; the outer optimiser is Adam. No backprop through unrolls (Metz 2019).
- **Initialise at Adam with a residual.** direction = f1 (Adam) + MLP residual, the residual's last layer zero at
  init (STAR / Celo "nominal term"). Gate = 1 and the pull is small at init. So φ₀ is a sensible rule and ES only has
  to improve it.
- **Every input is scale-free and per-tensor normalised and clipped.** There are **no horizon or progress features**:
  the rule cannot read t / T or the task count, only "has an anchor".
- **Randomised stream length during meta-training** (3-5 tasks). Evaluation at 4× length (20 tasks) and on other
  families.
- **Small rule: 45 meta-parameters**, given 6 antithetic pairs per iteration (VSML needed 1,024 for 2.4k).
- **Meta-train / meta-test separation.**
  - Width: hidden 50 for meta-training, hidden 100 at test.
  - Modality: MNIST permutations vs rotations and CLIP features.
  - Head size: 10 vs 20 / 100.
  - Data volume per task: 1,000 vs 9,000 / 4,500.
  - Baselines get their hyperparameters tuned on the same meta-training family, by the same criterion. This guards
    against attributing a hyperparameter-tuning gain to "meta-learning" (none of the surveyed continual-learning
    papers do this).

## 5. Corrections to the lab's earlier literature records

- **`kb/papers_D.jsonl` beaulieu2020anml.** It says ANML's gating is the interference-reduction mechanism. Frati et
  al. 2023 [FT] show removing the NM network changes nothing (67.6 vs 67.0); the head reset carries the effect.
  Proposed correction: relevance = "head reset on frozen features; learned gating not causal".
- **`kb/papers_D.jsonl` javed2019oml.** "Code not inspected." Code inspected:
  - evaluation uses Adam, re-initialises the head, and sweeps the learning rate per stream length;
  - the current code uses a single linear head;
  - the original meta-gradient was first order;
  - its out-of-family performance (Irie et al.; SB-MCL) is near SGD.
- **New claim proposal.** No published learned optimizer or meta-learned continual learner has been shown to transfer
  retention to a different stream family at more than 5 tasks. The strongest case is ACL: Omniglot / Mini-ImageNet →
  Split-MNIST, 2-5 tasks, below a 1.1k-image replay.

## 6. What our own experiment adds

See `PROGRESS.md` and `PROPOSAL_B1.md`. We meta-train a 45-parameter consolidation operator on short permutation
streams and test it on:
- 4× longer permutation streams;
- rotations;
- mixed streams;
- CIFAR-100 superclass domain-incremental on CLIP features;
- split CIFAR-100 class-incremental on CLIP features.

It is compared with fine-tune, L2, EWC and SI (tuned on the same meta-training family, and re-tuned on the test
family), replay at equal bytes and at 100 items, and a fresh learner. Results are in `RESULTS.md`.

**Outcome: the §3.2 / §3.3 predictions held.**
- The operator rediscovered tuned EWC in family.
- Out of family it transferred acquisition but not protection, and it lost to the hand rules it had matched by 0.02
  to 0.07.
- At 4× length it showed short-horizon bias, falling below fine-tune.
- It lost to equal-bytes replay everywhere.
- An operator meta-trained on rotations mirrored all of this: it tied EWC on rotations and lost on permutations.
