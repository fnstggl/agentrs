# LIT-B: Synaptic/functional preservation, replay and consolidation, LLM continual pre-training, biology

Team LIT-B, 2026-12-08. Scope: DIRECTIVE Part 1 §3 ("Synaptic and functional preservation", "Replay and
consolidation"), LLM continual pre-training, Part 2 "Biological intelligence", and §4 repository investigation for
these methods.

Machine-readable outputs:
- `kb/papers_B.jsonl`: 86 records (53 ML, 33 biology), all `verified: true`. Each was checked against a fetched
  source: an arXiv abs page, a Crossref DOI record, a PMLR/ECVA page or PubMed/PMC.
- `kb/repos_B.jsonl`: 12 repositories with commit SHA, licence and the exact file:line of the core update.

Evidence tags follow README.md: [PR] peer-reviewed, [PP] preprint, [THM-src] theorem in a cited source,
[EMP-src] empirical claim of a cited source, [CODE file:line@sha] read from code, [HYP] our hypothesis or derivation
(not yet proven in `theory/`), [PLANNED].

**Read depth.**
- *Full text (methods, setup, results, limitations):* EWC, Huszár, OGD, GPM, Adam-NSCL, O-LoRA, Self-Probe Gradients
  (CPLUS), Abbes et al. 2025, Ibrahim et al. 2024, stability gap, Hess et al., Three types (NMI tables), three-scenarios
  preprint, Mirzadeh 2020, Prabhu 2023, FRCL (setup), CLEAR (method), GDumb (method), BI-R (method).
- *Abstract level (records say so):* all other ML records.
- *Biology:* see §7 for which papers were read in full.

---

## 0. The problem these methods address, in one formula

The model f(x; θ) has been trained on old data D_old. A new update Δθ is computed from new data. Forgetting is the
change in old-task loss, L_old(θ+Δθ) − L_old(θ). The methods below differ in what they use to control that change:

| Family | What controls the change | Information retained about the past |
|---|---|---|
| Parameter regularisation | A penalty on Δθ (EWC, SI, MAS) | A curvature or importance vector |
| Functional regularisation | A penalty on Δf at some inputs (LwF, FRCL, FROMP, DER) | Inputs plus old outputs |
| Projection / constraint | Restricting Δθ to a subspace or sign pattern (OGD, OWM, GPM family, Adam-NSCL, GEM/A-GEM, CPL/CPLUS, O-LoRA) | Gradients, input bases, covariances or samples |
| Replay | Directly optimising the old loss again (ER, DER, CLEAR, MIR, GDumb, MER) | Stored data |
| Generative replay | Generated data (DGR, BI-R) | A generator |

**Only one of these mechanisms gives an exact invariant for nonlinear networks: layer-wise null-space constraints**
(§2.3), and only under conditions that most implementations violate. Everything else is approximate, first-order or
purely empirical.

---

## 1. Parameter regularisation (EWC, online EWC / P&C, SI, MAS, K-FAC Laplace)

**Mechanism** [PR]:
- *EWC* adds Σ_i (λ/2) F_i (θ_i − θ*_i)² with a diagonal Fisher at each task end, keeping one penalty per task
  (kirkpatrick2017ewc).
- *Huszár* shows the correct recursive Laplace update is a *single* penalty, centred on the latest mode, with
  accumulated precision. EWC's per-task form double-counts [THM-src huszar2018note]. Kirkpatrick et al. replied that
  the penalty is "empirically valid" (content not read).
- *Online EWC* (Progress & Compress) uses the single accumulated, decayed form. P&C pairs it with a fast active
  column distilled into a slow knowledge base: a constant-size, CLS-like two-timescale design [PR schwarz2018progress].
- *SI* accumulates a path-integral importance online (zenke2017si). *MAS* uses label-free output sensitivity
  (aljundi2018mas). *Ritter et al.* use block-diagonal K-FAC precision (ritter2018laplace).
- Benzing shows SI and MAS both approximate √Fisher: it is one family, not three independent baselines
  [PR benzing2022unifying].

**Guarantees:** none. The penalties are second-order local surrogates of the old loss (or of the log posterior). No
bound on forgetting is proved, and the approximation fails for large displacements.

**Task identity:**
- Boundaries are needed to anchor and consolidate.
- EWC's Atari experiments also gave the network task-specific biases and gains per layer, plus a task-recognition model
  [EMP-src kirkpatrick2017ewc, arXiv text l.213, l.234].
- Aljundi 2019 replaces boundaries with loss-plateau detection [PR aljundi2019taskfree].

**Stores:** no data, only 2-3 floats per parameter. **Growth:** none (offline EWC: penalty state per task).

**When it fails** (the decisive evidence):
- *Class-incremental (context must be inferred):* performance is indistinguishable from fine-tuning [EMP-src
  vandeven2022threetypes].
  - Split MNIST Class-IL: EWC 20.64, SI 21.20, fine-tuning 19.89, joint 98.17.
  - Split CIFAR-100 Class-IL: EWC 8.24, SI 8.10, fine-tuning 7.71, joint 49.78.
  - In Task-IL the same methods sit near joint (EWC 76.34 vs joint 78.78 on CIFAR-100).
  - Lesort et al. argue why: a penalty anchored on previous tasks carries no information for discriminating classes
    never trained together [PP lesort2019regshort].
- *Transient forgetting:* the stability gap appears after every task switch [PR delange2023stabilitygap].
- *Accumulated stiffness:* online variants keep adding precision, so plasticity falls (the same monotone-consolidation
  problem is reported for metaplastic BNNs, laborieux2021metaplastic).
- *Implementation sensitivity:*
  - The "Fisher" differs across reference code [CODE]:
    - GMvandeVen: true Fisher, batch size 1 (`continual_learner.py:199-309@e6d795aa`).
    - Avalanche: squared minibatch-mean gradient with true labels (`ewc.py:166-178@eb075be3`).
    - mammoth: empirical Fisher weighted by p(y_true) (`ewc_on.py:41-56@d5aa312e`).
  - The SI gradient also differs. GMvandeVen accumulates the gradient of the total loss after the Adam step. mammoth
    uses the task-loss gradient captured before the penalty.
  - Avalanche's baselines repo reports EWC (0.83 vs 0.94) and SI (0.83 vs 0.95) on permuted MNIST as **not reproduced**
    [CODE continual-learning-baselines README@4900462f].

**For CAM:** a cheap baseline for task- or domain-incremental streams only. It does not protect a shared world model
when context must be inferred.

## 2. Functional regularisation and projection

### 2.1 Functional regularisation (LwF, FRCL, FROMP)

- **LwF** distils old heads on *new-task* inputs [PR li2017lwf].
  - It works when input distributions overlap (Split CIFAR-100 Class-IL 25.57, better than EWC).
  - It fails when they do not (permuted MNIST Task-IL 69.84 in van de Ven & Tolias 2019).
- **FRCL** keeps a sparse-GP summary per task: inducing inputs plus a posterior over their function values. Later tasks
  get a KL penalty from that summary [PR titsias2020frcl]. It assumes known boundaries and task-specific output weights
  (multi-head), and stores raw inducing inputs.
- **FROMP** regularises outputs at a few "memorable" points under a DNN-to-GP kernel, via a modified Adam
  [PR pan2020fromp].
  - van de Ven 2022: FROMP reaches Split MNIST Class-IL 77.38, below plain ER (88.79) at 100 examples per class. It
    was not run on CIFAR-100 because of its computational cost [EMP-src].
- **Guarantees:** a variational bound for the GP model (FRCL), but no forgetting guarantee. The shared features still
  move.

### 2.2 Gradient/constraint methods that need stored data (GEM, A-GEM, CPL, CPLUS)

- **GEM** [PR lopezpaz2017gem]:
  - Constraint: ⟨g̃, g_k⟩ ≥ 0 for every past task k, solved as a dual QP each step.
  - Guarantee: *first-order only*. An infinitesimal step does not increase the memory losses. Nothing holds for finite
    steps or for data not in memory.
  - Official code uses plain SGD (`model/gem.py:111, 208-213@34c6b8e9`), so the realised step satisfies the
    constraint. Licence is CC BY-NC.
- **A-GEM** [PR chaudhry2019agem]: one constraint on the average memory gradient. At equal memory it is clearly
  *worse than plain ER* [EMP-src vandeven2022threetypes]:

  | Benchmark (Class-IL) | A-GEM | ER |
  |---|---|---|
  | Split MNIST | 65.10 | 88.79 |
  | Split CIFAR-100 | 20.38 | 37.57 |

- **CPL** (2026) freezes, coordinate by coordinate, the parameters whose update conflicts in sign with the
  old-knowledge gradient [PP yang2026cpl].
- **CPLUS, "Continual Learning via Self-Probe Gradients"** (Cho, Chunara, Cha, arXiv 2609.32771, Sep 2026; found and
  read in full) [PP cho2026cplus]:
  - *Probes:* the frozen base LM generates 512 "self-probes" by 2-shot prompting from a few anchors, labelled with its
    own predictions.
  - *Mask:* each epoch the anchor and probe gradients are blended into ĝ. The **AdamW-proposed update δ_t (not the raw
    gradient)** is masked coordinate-wise, m_i = 1[ĝ_i δ_i ≤ 0], and the mask is smoothed by an EMA (β = 0.9).
  - *Guarantee:* the binary mask guarantees ĝᵀ(m⊙δ) ≤ 0 against the *cached* gradient. The authors state that the EMA
    version is "a controlled relaxation rather than a strict per-step safety guarantee".
  - *Results* [EMP-src]:
    - Higher retention than the best baseline in 70 of 72 Qwen3 settings.
    - +7.73 points with 4-8 anchors.
    - 4-task sequence: 78.87% vs 69.73% for replay.
  - *Probes as targets vs as gradients:* used as gradient signals, the same probes preserve more than when replayed as
    training targets.

### 2.3 Projection methods without stored data, and what they really guarantee

**Two different kinds of "orthogonality" are conflated in the literature:**

1. **Parameter-gradient orthogonality (OGD)** [PR farajtabar2020ogd]:
   - Stores ∇_θ f(x; θ*_A) for up to 200 points per task and projects new gradients orthogonal to their span.
   - Its theorem is only that the projected direction is still a descent direction (Lemma 3.1).
   - Preservation is *first-order around θ*_A*, and assumes the gradients do not change ("locality"). The authors
     write that large learning rates violate this assumption. They used plain SGD at lr 1e-3, batch 10, on a 2×100 MLP.
   - Bennani et al. prove OGD is robust to forgetting *in the NTK (linearised) regime*. They identify NTK variation as
     the practical limit [PP bennani2020ogdgen].
   - Memory is |θ| × n × T, and grows per task. **No official code exists**; the closest is the Bennani OGD+ repo,
     which does manual plain SGD (`ogd/ogd_core_new.py:199-219@b633f2c5`).
2. **Layer-input null-space constraints (OWM, GPM, Adam-NSCL)** [PR zeng2019owm, saha2021gpm, wang2021adamnscl]:
   - For a linear or conv layer, ΔW x = 0 for every old input x in the protected span. Then that layer's outputs on old
     data are unchanged.
   - Adam-NSCL's Lemma 1/2 [THM-src] chains this layer by layer: if every layer's update lies in the null space of
     *that layer's* old-input matrix, then f(X_old; θ_new) = f(X_old; θ_old) *exactly*. Old inputs to each layer are
     unchanged because all earlier layers preserved them.
   - This is **exact functional preservation in a nonlinear network**, which answers DIRECTIVE §5's question in part.
   - The uncentered covariance Σ_x x xᵀ has the same null space as the stored inputs. So a d_l × d_l sufficient
     statistic replaces the data. It is the same object as RLS's A matrix in DIRECTIVE §6 [HYP: the identity is
     elementary; formal statement for `theory/`].

**Conditions for the exact invariant** (derived from the lemma and from reading the code; [HYP] until written up in
`theory/`):
- **(a) The null space is exact.**
  - GPM keeps bases covering an energy fraction ε_th < 1 of only ~125 samples per task (`main_cifar100.py:188-277`).
  - Adam-NSCL keeps eigenvectors with eigenvalue ≤ a·λ_min (a = 10 or 30).
  - Both are *approximate* null spaces.
- **(b) No bias or normalisation change on old data.** A bias acts like an input coordinate that is always 1, which
  always lies in the old span, so biases must be frozen.
  - GPM uses no biases and freezes BN after task 1. Its BN runs with `track_running_stats=False`, so test-time
    predictions use test-batch statistics (transductive BN) [CODE].
  - Adam-NSCL lets BN running statistics keep updating and puts only an EWC penalty on BN affine parameters
    [CODE `svd_agent.py:30-57`].
- **(c) The realised parameter displacement is projected, not only the raw gradient.** See the table below.
- **(d) Only the stored/spanned set is guaranteed.**
  - Unseen old-task inputs are protected at layer 1 only insofar as they lie in the protected span.
  - Their deeper activations can leave the protected subspace, so test-set retention is empirical.
- **(e) Weight decay must be inside the projection or switched off.** Decoupled weight decay (AdamW) shrinks W in
  every direction, which changes Wx for old x [HYP].

**Saturation is unavoidable.** The protected span only grows. Once the old activations span R^{d_l}, the layer can no
longer learn.
- GPM therefore raises ε_th per task (0.97 + 0.003·t on CIFAR-100) [CODE].
- GPM reports BWT = 0.00 on 20-task miniImageNet, but with task-specific heads and task ID at test [EMP-src].
- SGP replaces removal with attenuation (no exact preservation). TRGP reuses old subspaces through per-task scale
  matrices, which needs task ID at test and adds parameters each task [CODE]. CUBER allows selective updates to
  positively correlated old tasks [PR lin2022cuber].

**Optimizer placement (DIRECTIVE §8: "projecting the raw gradient alone may not constrain the final Adam or momentum
update")**, from the official or reference code [CODE, details in `kb/repos_B.jsonl`]:

| Method / repo @sha | Tensor projected | Placement | Optimizer in scripts | Realised step constrained? |
|---|---|---|---|---|
| GPM `main_cifar100.py:133-159,325`@1a238ec9 | raw `.grad` (g − gUUᵀ); BN grads zeroed | before `optimizer.step()` | plain SGD (`--momentum` flag declared, unused) | yes (approx. basis) |
| TRGP `main_cifar100.py:352-387`@a4b67bcd | raw `.grad` | before step | plain SGD | yes, but per-task scales |
| SGP images `main_sgp_cifar100.py:132-158`@a80e5eac | raw `.grad`, scaled (UΛUᵀ) | before step | plain SGD | partially (by design) |
| SGP RL `rl_module/adam_custom.py:31-50`@a80e5eac | Adam direction m̂/(√v̂+ε) | inside custom Adam | custom Adam | yes; **no** without `--custom_adam` |
| Adam-NSCL `optim/adam_svd.py:57-114`@a2f39b42 | final Adam update (moments from raw grad) | inside optimizer | Adam | yes, but T = BBᵀ/‖BBᵀ‖_F is a *scaled* projector; covariance from per-batch *means* |
| OGD+ `ogd/ogd_core_new.py:199-219`@b633f2c5 | flattened trunk grad | manual θ −= lr·g̃ | plain SGD | yes (first-order basis) |
| GEM official `model/gem.py:208-213`@34c6b8e9 | `.grad` via QP | before `opt.step()` | plain SGD | yes |
| A-GEM official `model/model.py:1164-1186`@45421499 | grads | before `apply_gradients` | SGD default (Adam/momentum selectable) | only with SGD |
| GMvandeVen A-GEM/OWM `models/classifier.py:307-417`@e6d795aa | `.grad` | before `optimizer.step()` | **Adam default** | **no** |
| Avalanche GEM/A-GEM `sgd_update.py:38-43`@eb075be3 | `.grad` (after_backward) | before `optimizer_step()` | user's choice; baselines GEM script uses **SGD momentum 0.9** | **no** for that script |
| O-LoRA `uie_trainer_lora.py:90-109`@07117e1f | none (soft L1 penalty on A_oldA_newᵀ; paper says squared) | loss term | AdamW | **no** constraint |
| CPLUS (paper App. C.5) | AdamW proposal δ_t, masked coordinate-wise | after optimizer proposal | AdamW | first-order sign condition, relaxed by EMA |

Why projecting the raw gradient does not suffice [HYP: elementary, to be written up]:
- **Adam:** it divides element-wise by √v̂, which maps a vector in a non-axis-aligned subspace out of that subspace.
- **Momentum:** the buffer carries components computed under the *previous* constraint set into the new one, unless it
  is reset or projected when the constraints change.

**O-LoRA** [PR wang2023olora]:
- Orthogonality between LoRA A-matrices is not orthogonality to old tasks' inputs. A new adapter still acts on old
  inputs, so nothing is guaranteed.
- It grows by rank r per task per adapted matrix.
- On the 15-task "long" benchmark it scores below per-task fine-tuning and ProgPrompt:

  | Method | Accuracy |
  |---|---|
  | O-LoRA | 69.6 |
  | ProgPrompt | 77.9 |
  | PerTaskFT | 78.1 |

## 3. Replay and consolidation

**Plain replay is the most robust family in every scenario and at every scale checked.**
- **Tiny-memory ER** beats specialised methods in single-pass settings, and repeated training on tiny memories improves
  generalisation [PP chaudhry2019tiny]. Hsu et al. find naive rehearsal competitive [workshop hsu2018reevaluating].
- **Class-IL ER** (100 examples per class): 88.79 on Split MNIST and 37.57 on Split CIFAR-100 [EMP-src
  vandeven2022threetypes]. On CIFAR-100 it beats A-GEM, DGR, BI-R and every regulariser. Only the generative
  classifier (46.83) is higher.
- **Under a per-step compute budget,** no traditional CL method beats uniform sampling from memory
  [PR prabhu2023budget].
- **DER/DER++** store logits with reservoir sampling and replay them as function-space targets [PR buzzega2020der].
  - The loss is CE + α·MSE(logits) + β·CE(labels), using two buffer batches, with SGD and no momentum
    [CODE `models/derpp.py:32-60@d5aa312e`].
  - It needs no task boundaries. Stored logits are never refreshed (X-DER revises them).
- **CLEAR** [PR rolnick2019clear]:
  - Task-free RL: 50-50 new/replay experience with V-trace, plus behavioural cloning (KL on policy, L2 on value) on
    replayed data.
  - Ablating cloning increases forgetting. This is the most CAM-relevant replay baseline.
- **Sampling refinements:**
  - MIR picks the samples most interfered by a virtual step [PR aljundi2019mir].
  - GSS selects samples by gradient diversity [PR aljundi2019gss].
  - ER-ACE adds an asymmetric loss against abrupt representation change at class arrival [PR caccia2022erace].
  - Gains are modest and shrink under compute matching.
- **GDumb** never learns continually: it retrains from scratch on a class-balanced memory, yet matches or beats CL
  methods [PR prabhu2020gdumb]. Avalanche reproduction: Split MNIST Class-IL 0.97 [CODE baselines README]. **Any CAM
  claim must beat "retrain on the archive" at matched storage and compute.**
- **Gradient alignment (MER)** [PR riemer2019mer, abbes2025revisiting]:
  - MER combines Reptile with reservoir replay. Its implicit objective rewards ⟨∇L_i, ∇L_j⟩ > 0.
  - Abbes et al. make it essentially free: interpolate θ ← θ_{t−k} + ε(θ_t − θ_{t−k}) with k = 500 and ε = 0.1.
  - In 100B-token-per-language LLM pre-training, adding it to replay reduces forgetting and improves downstream score.
    At 560M, 25% replay + Reptile scores 67.5 vs 67.33 for the *joint* model.
- **Generative replay:**
  - Pixel-space DGR collapses on complex data: Split CIFAR-100 Class-IL 9.67 vs 7.71 without replay [EMP-src].
  - BI-R works by replaying *internal* representations above a frozen pre-trained conv stack, with conditional and
    gated replay through feedback [PR vandeven2020bir]. It still trails exemplar ER on CIFAR-100 Class-IL (25.81 vs
    37.57).
  - BI-R's own caveat: internal replay requires that the non-replayed early layers barely change.

**Guarantees:** none, but replay is the only family that directly optimises (an estimate of) the joint objective.
Joint training is the reference point. Even *exact* incremental joint training shows the stability gap
[EMP-src hess2023twoperspectives].

## 4. LLM continual pre-training: what scales

- **Ibrahim et al. 2024** (TMLR) [PR ibrahim2024simple]:
  - Recipe: LR re-warming and re-decaying plus replay (5% for Pile→SlimPajama, 25% for Pile→German).
  - It **matches re-training from scratch on the union of the data**, by final loss and average evaluation score, at
    405M (weak and strong shift) and 10B (weak shift), for a fraction of the compute.
  - "Infinite" LR schedules avoid re-warming-induced forgetting.
  - Authors' limitations: two model sizes, single seeds, few datasets.
- **Gupta et al. 2023** [PP gupta2023rewarm]: re-warming first increases loss but helps downstream in the long run.
  The LR schedule is itself a forgetting variable.
- **Abbes et al. 2025** (CoLLAs) [PR abbes2025revisiting]:
  - Replay of 25% is a better use of compute than a larger model; 50% replay is not.
  - Cheap MER adds benefit at 99M to 6B parameters.
- **Biderman et al. 2024** [PR biderman2024lora]: "LoRA learns less and forgets less". Full fine-tuning learns
  perturbations of 10-100× higher rank. Adapter-based retention costs plasticity.
- **Luo et al. 2023** [PP luo2023empirical]: forgetting during continual instruction tuning grows with scale in the
  1B-7B range.
- **CPLUS and O-LoRA:** see §2.

**Bottom line:** at LLM scale, published practice that actually matches joint training is *replay + schedule
control* (+ cheap gradient alignment). Projection and soft-mask methods are evaluated on far shorter sequences
(4-15 tasks) [EMP-src].

## 5. Empirical standings under fair comparisons

**Scenario matters more than method** [EMP-src vandeven2022threetypes, conv layers pre-trained for CIFAR, 100
exemplars per class]:

| Split CIFAR-100 | Task-IL | Domain-IL | Class-IL |
|---|---|---|---|
| Fine-tuning (none) | 61.43 | 18.42 | 7.71 |
| Joint | 78.78 | 46.85 | 49.78 |
| EWC / SI | 76.34 / 74.84 | 21.65 / 22.58 | 8.24 / 8.10 |
| LwF | 78.59 | 29.45 | 25.57 |
| A-GEM | 73.30 | 20.51 | 20.38 |
| DGR / BI-R | 71.40 / 79.14 | 20.52 / 30.26 | 9.67 / 25.81 |
| ER | 76.43 | 39.00 | 37.57 |
| iCaRL / Generative classifier | – | – | 37.83 / 46.83 |
| XdG (task ID needed) / Separate networks | 69.86 / 76.83 | – | – |

Readings:
- **Task-IL** (task ID given) is nearly solved by everything, including EWC.
- **Class-IL** (context inferred) separates the families: regularisation ≈ fine-tuning, and replay and
  template/generative classifiers dominate.
- **GPM-family "zero forgetting" results are Task-IL** with multi-head and test-time task ID, except PMNIST. They are
  *oracle-routing* numbers in DIRECTIVE §7's sense.
- **Online and compute-budgeted settings:** uniform ER is the frontier [PR prabhu2023budget, PP chaudhry2019tiny].
- **Worst case:** all of ER, GEM, EWC, SI and LwF show the stability gap. Average-at-task-end metrics hide it
  [PR delange2023stabilitygap].
- **Training regime confounds:**
  - A tuned plain-SGD regime (dropout, LR decay, small batches) rivals many CL methods. The second-order bound is
    F₁ ≤ ½ λ_max(H₁)‖Δw‖² [PR mirzadeh2020regimes].
  - Width alone reduces forgetting [PR mirzadeh2022wide].
  - Continual and multitask minima are often linearly connected [PR mirzadeh2021lmc].

## 6. Compute, memory and storage costs

Derived from the mechanisms and code read; "P" is the number of parameters, d_l is the input dimension of layer l, T
is the number of tasks. All rows are [HYP] (our accounting).

| Method | Persistent state | Extra compute per step | Per-boundary compute |
|---|---|---|---|
| EWC (offline / online), MAS | 2P per task / 2P | O(P) penalty | Fisher pass (N backward passes at batch 1 for the true Fisher) |
| SI | 3P | O(P) | O(P) |
| LwF | copy of previous model | +1 forward | – |
| FRCL / FROMP | M inputs + M×M posterior / Jacobians per task | kernel terms, O(M³) | inducing-point optimisation |
| OGD | n·T·P (dense gradient basis) | O(nTP) projection | n backward passes + Gram-Schmidt |
| OWM / GPM / Adam-NSCL | Σ_l d_l² (bounded, independent of T) | O(Σ_l d_l²·out_l) projection | SVD/eigendecomposition per layer |
| GEM / A-GEM | raw memory | T backward passes + QP / +1 backward | – |
| ER / DER++ / CLEAR | raw buffer (+ logits, policy, values) | +1-2 forward/backward (CLEAR: 50% of batch) | – |
| MER original / Abbes cheap MER | raw buffer | many sequential inner steps / an interpolation every 500 steps | – |
| DGR / BI-R | generator (≈ another model) | ≈ 2× | generator training |
| GDumb | raw memory | – | full retraining at every query |
| O-LoRA | r(d_in + d_out) per adapted matrix per task | penalty over all old A | – |
| CPLUS | anchors + 512-probe bank | O(P) masking | preservation gradients once per epoch; probe generation once |
| LLM CPT replay | all previous tokens on disk | fraction α of the token budget | – |

## 7. Biology: principles with credible computational counterparts

**Read depth (biology fork).**
- *Full or methods-level read:* Fusi 2005, Benna & Fusi 2016, Roxin & Fusi 2013, Masse 2018, Kaplanis 2018,
  Laborieux 2021, Tadros 2022, Iyer 2022, Aimone 2009, Hayes 2021, Draelos 2017, Clopath 2008.
- *Abstract level:* the remaining 21.

| Principle | Biological evidence | Computational counterpart | ML evidence | Strength |
|---|---|---|---|---|
| Synaptic tagging and capture: a labile change plus a tag; consolidation only if a plasticity-protein trigger arrives within ~hours | [PR frey1997tagging, redondo2011stc]; models [PR clopath2008ttc, ziegler2015consolidation] | A fast reversible delta plus a per-weight eligibility tag, committed only on a global salience or verification signal | none at scale | [HYP] for CAM. Matches DIRECTIVE §8 "evaluate before committing" |
| Complementary learning systems / systems consolidation | [PR mcclelland1995cls, kumaran2016cls, mcclelland2020integration, squire1995retrograde, frankland2005remote] | A fast episodic store, slow interleaved consolidation into shared weights, schema-consistent fast learning | Replay family (§3); P&C | Strong *empirically* via replay; the "consolidation into weights" step is an assumption |
| Hippocampal replay / sleep | [PR wilson1994reactivation, diekelmann2010sleep, tononi2014shy] | Offline replay phases; latent replay; homeostatic renormalisation | Tadros 2022 SRC: incremental MNIST 48.5% vs fine-tuning 19.5%, OWM 77.0%, joint 98.0% [EMP-src tadros2022sleep]; it helps rehearsal more than it replaces it | Weak to moderate |
| Representation drift breaks episodic indices unless replay re-indexes them | [PR kali2004offline] | Version feature-keyed memories (RLS statistics on φ(s,a), latent buffers) and re-encode or backfill from raw archives | Implicit in BI-R's frozen-encoder requirement | Strong conceptual warning for CAM |
| Metaplasticity / complex synapses | [PR abraham1996metaplasticity]; theory [THM-src fusi2005cascade, benna2016synaptic, roxin2013partitioning] | Per-parameter multi-timescale hidden variables (Benna-Fusi chains); modulate the *final optimizer step* by consolidation state | Kaplanis 2018: 30 variables per parameter, 2 alternating tasks, task-specific gains/biases, larger Atari DQNs "struggled" [EMP-src]. Laborieux 2021: f_meta applied to the Adam update, task-free, matches EWC on 6 permuted-MNIST tasks, monotone consolidation erodes plasticity [EMP-src] | Theory: graceful (power-law) forgetting, **never zero**. ML: weak |
| Context-dependent gating (dendrites, inhibition) | [PR cichon2015branch] | Sparse per-context unit gating plus stabilisation | XdG + SI/EWC: 95.4% after 100 permuted-MNIST tasks, **task ID at train and test** (EWC 70.8, SI 82.3, XdG alone 61.4) [EMP-src masse2018xdg]. Active dendrites with inferred context: 76.9% / 81.4% (given at train); 91.6% with SI [EMP-src iyer2022dendrites] | Strong with oracle context; much weaker inferred |
| Adult neurogenesis / structural plasticity | [PR aimone2006time, aimone2009neurogenesis, aimone2014physrev, yang2009spines] | Novelty-triggered allocation of new, initially hyper-plastic units that mature (stabilise); sparse permanent increments | Draelos 2017: grow units on reconstruction error, replay from per-class latent mean and covariance, small scale [EMP-src] | Weak ML evidence; principled growth policy |

**What the complex-synapse theorems actually say** [THM-src; assumptions: random uncorrelated patterns, bounded
synapses, ideal observer]:

| Synapse model | Lifetime | Notes |
|---|---|---|
| Fast binary | ~ log N | |
| Cascade | within a log factor of √N | initial SNR ~ √N / ln N |
| Benna-Fusi chains | ~ N / log N | SNR ~ 1/√t; the number of variables per synapse grows like log(target lifetime) |

These are statements about decay *rate* for random memories. They are not zero-forgetting results, and they do not
cover the shared structured representations that gradient training builds.

---

## 8. Which guarantees are real

| Claim in literature | What is actually established | Tag |
|---|---|---|
| EWC/SI/MAS "protect important weights" | No bound; a local quadratic surrogate; fails in Class-IL | [PR], [EMP-src] |
| GEM/A-GEM "do not increase old loss" | First-order and per step; only on memory samples; only if the realised step equals the projected gradient | [PR], [CODE] |
| OGD "no forgetting" | Proven only in the NTK/linearised regime (Bennani); first-order otherwise | [THM-src], [PP] |
| GPM/Adam-NSCL "null space ⇒ no forgetting" | **Exact** on spanned old inputs for nets of linear layers + fixed nonlinearities, *if* the null space is exact, biases/normalisation are fixed and the realised step is projected. Published implementations use approximate null spaces (and Adam-NSCL lets BN drift). Reported BWT = 0.00 is multi-head Task-IL | [THM-src] lemma, [CODE], [HYP] conditions |
| O-LoRA "orthogonal subspaces minimise interference" | Soft penalty; no input-space guarantee | [CODE], [HYP] |
| CPLUS | Cached first-order sign condition, relaxed by EMA (authors) | [PP] |
| Replay / LLM CPT recipes | No guarantee; empirically matches joint training in LLM CPT at the scales tested | [EMP-src] |
| Complex synapses | Power-law, not zero, forgetting for random memories | [THM-src] |

## 9. The 10 most decision-relevant findings for CAM

1. **Exact retention without stored data is possible only through layer-wise input null spaces or structural
   isolation, and it saturates.**
   - The Adam-NSCL lemma gives exact preservation on old (spanned) inputs in a nonlinear network [THM-src].
   - Capacity per layer is d_l minus the rank of the old inputs, so long streams require growth or approximation
     [HYP].
   - Architecture C should implement exact (unthresholded) null spaces with saturation metrics and a growth trigger.
2. **Project the realised update, not the gradient.**
   - Correct: GPM/GEM/OGD code (plain SGD) and Adam-NSCL / SGP-custom-Adam (project the Adam step).
   - Incorrect: GMvandeVen's A-GEM/OWM (Adam), Avalanche's GEM script (momentum 0.9), SGP without `--custom_adam`
     [CODE].
   - Also reset or project momentum when constraints change, and keep weight decay inside the projection [HYP].
3. **The layer covariance Σ xxᵀ is the shared object of architectures A and C.**
   - The same per-layer sufficient statistic defines RLS/ridge heads and the null-space projector [HYP].
   - Under layer-wise null-space training, old inputs' activations do not drift, so these statistics stay valid for old
     data. Under any other training they go stale (Káli & Dayan) [PR, HYP].
4. **Parameter regularisation is a baseline, not a candidate.** It collapses to fine-tuning when context must be
   inferred [EMP-src, PP lesort2019regshort]. CAM's streams are task-free with inferred context.
5. **Replay is the empirical frontier** across scenarios, under compute budgets (uniform ER) and at LLM scale (5-25%
   replay plus LR re-warm/re-decay matches retraining) [EMP-src]. If CAM may keep an append-only archive (DIRECTIVE
   §11), compute-matched uniform replay (+ DER-style output storage, + CLEAR cloning for RL) is the bar every
   architecture must clear.
6. **"Zero forgetting" numbers in the projection literature are oracle-routing numbers.** They are multi-head with task
   ID at test, often with transductive BN. Report them only as such (DIRECTIVE §7).
7. **The stability gap is universal for loss-based methods,** even with the exact joint objective
   [EMP-src delange2023, hess2023]. Worst-case (per-update) retention needs either hard constraints or "evaluate the
   candidate update on held-out old capabilities before committing". Biology's tag-then-capture (STC) is the same
   design.
8. **Gradient alignment is the cheapest mechanism with evidence of *positive* transfer on top of protection.** Reptile
   interpolation every k steps (MER) improves replay at LLM scale with negligible overhead [EMP-src
   abbes2025revisiting].
9. **Generated data are useful as preservation *signals* rather than training targets.**
   - CPLUS: self-probe gradients gate the AdamW update and beat replaying the same probes [PP].
   - BI-R: generated replay works only in a frozen latent space.
   - For a world model, model-generated transitions can gate updates. Ground-truth retention still requires archived
     real transitions [HYP].
10. **Biology offers graceful, not zero, forgetting.**
    - Complex-synapse theory gives power-law decay for random memories [THM-src].
    - The best bio-inspired retention (XdG 95.4% over 100 tasks) needs oracle context [EMP-src].
    - The translatable principles are: multi-timescale per-parameter state applied to the realised step, novelty- or
      verification-gated consolidation, sparse context gating with *learned* routing, and maturing new units. All are
      empirical bets [HYP].

## 10. Open questions (also appended to kb/open_questions.md)

- **Exact null-space training on CAM streams:**
  - How quickly does the protected span saturate per layer?
  - What is retention on *unseen* old-task inputs, compared with the guaranteed retention on stored ones?
  - Does a stability gap appear when the realised step is exactly projected? [PLANNED for architecture C]
- **Optimizer state:** can Adam's moments be made constraint-consistent, for example by projecting m and adapting v,
  without destroying Adam's benefits? How much does a momentum carry-over at task switches violate constraints in
  practice?
- **Compute-matched replay vs projection** when an archive is allowed: is there any regime (long streams, tight
  storage) where projection or regularisation wins?
- **Self-probes for world models:** do model-generated transitions provide a broader preservation signal than a few
  archived ones, as CPLUS found for LMs?
- **Consolidation triggers:** does novelty- or verification-gated consolidation (STC-like) beat boundary- or
  plateau-triggered consolidation on task-free streams?
- **Statistics under drift:** how should RLS/null-space statistics be versioned when the encoder must change
  (Káli & Dayan)?

## 11. What could not be verified or done

- **OGD:** no official implementation exists (web and GitHub search). The record uses the Bennani OGD+ repo.
- **Bennani 2020 venue:** the ICML 2020 Lifelong Learning workshop venue is taken from the repo README and not
  verified.
- **Kirkpatrick et al. 2018 reply:** metadata only; content not read.
- **CUBER:** code not inspected. Its theory was read at abstract level only.
- **Code not inspected** for CLEAR, MIR, GDumb, MER, FROMP, OWM, CPLUS or CPL (URLs recorded).
- **Biology:** Kudithipudi 2022 is abstract-blocked (metadata via Crossref). Masse and Iyer code was not checked.
- **Download-size rule breach:** the O-LoRA clone was 435 MB, over the 300 MB limit. Its bundled logs and data were deleted
  immediately and only the code was read.
- **Reproduction:** nothing was trained or reproduced (`reproduced: false` everywhere).
