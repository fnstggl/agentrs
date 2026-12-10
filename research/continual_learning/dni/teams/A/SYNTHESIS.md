# SYNTHESIS — can a network develop without overwriting what it knows? (Team A, RQ-A)

Sources and grades:
- **[V]** = read this session from the primary source: arXiv HTML full text and, where linked, the official code.
  Covers SEMA, LMC (+ code), MNTDP, Learn-to-Grow, GradMax (+ code), NORTH* (+ code listing), DEN, HAT (+ code).
- **[K]** = from my prior reading of the paper, not re-read this session: Net2Net, Network Morphism, PNN, PackNet.
  Facts marked [K] are the standard, widely reproduced descriptions; numbers from them are not quoted.
- **[EMP-A]** = our own discovery runs this session (dni/lab/LOG.jsonl, team A; run ids in §5).

This document builds on `lit/CONSOLIDATED_REVIEW.md` (M5 structural isolation, M8 routing, Q1/Q2) and
`theory/ROUTING_IMPOSSIBILITY.md`. It does not repeat them.

---------------------------------------------------------------------------------------------------------------------

## 0. The frame: three separate design decisions

Every developmental method makes three decisions, and the literature mostly makes only two of them.

1. **Expansion operator** — how new parameters enter, and whether f_new = f_old at birth.
   Examples: Net2Net replication, Network-Morphism decomposition, zero fan-in or zero fan-out (GradMax / NORTH*),
   zero-initialised lateral adapters (PNN), new modules (LMC, SEMA, MNTDP), new layers chosen by search (LTG).
2. **Training invariant after birth** — what is guaranteed to stay fixed while the new part trains.
   Examples: freeze old parameters (PNN, MNTDP, LMC, SEMA), mask gradients (PackNet, HAT), penalise drift (DEN, LTG
   "tune"), or nothing (Net2Net, Morphism, GradMax, NORTH*).
3. **Access path at inference** — how an input reaches the protected computation.
   Examples: a task label (PNN, PackNet, HAT, DEN, MNTDP), a learned router or density test (LMC, SEMA), or nothing
   to choose because one network serves everything (the growth-for-training papers).

**Retention is the product of (2) and (3), not either one.** Function-preserving initialisation (1) is only the
t = 0 case of (2).

The directive's warning "function-preserving initialisation does not solve forgetting" is exactly this: (1) without (2)
protects nothing once training resumes. GradMax says so explicitly: the new fan-in leaves zero on the first step and
"no further correction is applied" [V].

Every exact invariant in (2) in this literature holds for a parameter set. Whether it holds for a *capability* depends
entirely on (3).

---------------------------------------------------------------------------------------------------------------------

## 1. The papers through the eleven questions (Part 7 §6)

Columns:
- Q1 what it solves
- Q2 persistent information retained
- Q3 assumptions that make it work
- Q4 inference-time information
- Q5 does the representation learn
- Q6 can it grow
- Q7 are old capabilities protected
- Q8 forward transfer shown
- Q9 survives restarts
- Q10 realistic scale
- Q11 why it cannot already meet our objective

### 1.1 Expansion operators without a retention invariant

**Net2Net (Chen, Goodfellow & Shlens, ICLR 2016) [K]**

- Q1: transfer a trained net into a larger one without loss, to speed up training.
  - Net2WiderNet: replicate unit g(j) and divide its outgoing weights by its replication count. This is exact for
    any activation; noise is then added to break symmetry.
  - Net2DeeperNet: insert an identity layer. Exact only if φ(Iφ(v)) = φ(v), which holds for ReLU and not for
    sigmoid; batch norm must be set to undo itself.
- Q2: the teacher's weights. Q3: an idempotent activation for deepening.
- Q4: nothing. Single task.
- Q5-Q6: yes, everything retrains.
- Q7: **no**. The replicas diverge immediately.
- Q8: faster convergence, not continual transfer. Q9: trivially (weights).
- Q10: ImageNet Inception.
- Q11: there is no invariant after birth (decision 2 is empty).

**Network Morphism (Wei, Wang, Rui & Chen, ICML 2016) [K]**

- Q1: morph a parent into a child (deeper, wider, larger kernel, sub-net) with an identical function.
  - It solves the morphism equation for a decomposition of a layer, using deconvolution-based iterative solves.
  - It handles arbitrary non-linearities with a parametric activation that starts as the identity and is morphed
    toward the real one. This avoids Net2Net's sparse identity initialisation.
- Q2-Q4: as for Net2Net.
- Q7: **no**. Q8: faster training of the child.
- Q11: same as Net2Net. Morphism only adds richer exact birth operators.

**GradMax (Evci et al., ICLR 2022) [V]**

- Q1: *how* to initialise new neurons so that growth helps training.
  - Fan-in W_l^new = 0, and f(0) = 0, f'(0) = 1. Hence h^new = 0 and the function is preserved at insertion.
  - Fan-out maximises the gradient norm of the new weights, ||W_{l+1}^new,T E[∂L/∂z_{l+1} h_{l−1}^T]||_F, under a
    norm bound (Eq. 12).
  - Closed form: the top-k singular vectors of E[∂L/∂z_{l+1} h_{l−1}^T], rescaled to the mean existing norm.
  - Code: growneuron/growers.py `AddGradmax`, arpack SVD, epsilon = 0 fan-in.
- Q2: nothing beyond the weights.
- Q3: f(0) = 0 with f'(0) ≠ 0 (no RBFs). Batch norm is unstable at zero input (App. C).
- Q4: nothing. Single task.
- Q5: yes. Q6: yes, but **when / where come from a fixed schedule** ("we keep the growing schedule fixed"; singular
  values are suggested as a future trigger).
- Q7: no. Q8: not a continual-learning paper; continual learning appears only in related work.
- Q10: ImageNet MobileNet-v1, 66.9 random-grow → 68.6 GradMax vs 70.8 for the big baseline.
- Q11: no invariant, no trigger, no CL evaluation.
- **Its value to us:** E[∂L_new/∂z h^T] is a principled *where/how* signal for growth driven by the new data. See §3(d).

**NORTH* (Maile et al., AutoML-Conf 2022) [V]**

- Q1: *when, where, how* to add neurons during single-task training.
  - "When / where": a per-layer, per-step trigger on the ε-effective-rank fraction of activations (Eq. 2) or of
    weights (Eq. 4), compared against γ × its value at initialisation (Eq. 3). Alternatively, the number of
    singular values of (∂L/∂Z_{l+1})H_{l−1}^T above the existing fan-in/out gradient norms (Eq. 6).
  - "How": NORTH-Select / Pre / Random / Weight initialisations, with fan-out 0, so birth is function-preserving.
- Q2-Q4: as for GradMax.
- Q6: yes, and triggered by **measured saturation, not task boundaries**. Of all the papers here, this is the only
  triggering mechanism of the kind the brief asks for.
- Q7: no.
- Q8: "outperforms even Big Static with less than half as many parameters" on CIFAR (Sec. 4.3). Exact numbers not
  extracted.
- Q10: VGG-11 / WRN-28 on CIFAR.
- Q11: no retention invariant. The saturation it measures is representational redundancy, not "the new task cannot
  be fitted without writing protected units".

### 1.2 Isolation with task-conditioned access

**Progressive Neural Networks (Rusu et al., 2016) [K]**

- Q1: transfer to a sequence of tasks with zero forgetting.
  - Column k: h_i^(k) = f(W_i^(k) h_{i−1}^(k) + Σ_{j<k} U_i^(k:j) a(h_{i−1}^(j))).
  - Laterals are non-linear adapters with learned scalars and dimensionality reduction.
  - Old columns are frozen.
- Q2: all old columns.
- Q3: **the task label selects the column**.
- Q4: task id.
- Q5: new columns learn; old ones are frozen.
- Q6: yes. Growth is linear in columns and quadratic in laterals.
- Q7: exactly, given the label.
- Q8: yes. Transfer scores on Atari, Pong variants and Labyrinth.
- Q9: yes. Q10: RL tasks, a handful of columns.
- Q11: the label. No column is ever reused without one. Growth is per task, not per need.
- [EMP-A]: on 50-task mnist_shift with 1,000 examples per task, our PNN is at plasticity 1.005, i.e. no measurable
  forward transfer at this data size (§5).

**PackNet (Mallya & Lazebnik, CVPR 2018) [K]**

- Q1: pack many tasks into one fixed network.
  - Train on the free weights, prune the lowest-magnitude fraction of this task's weights, retrain briefly, then
    freeze them.
  - Biases and batch norm are frozen after task 1.
  - A per-task binary mask is used at test.
- Q2: masks + weights. Q3: task id at test; enough redundancy to prune.
- Q4: task id.
- Q5: only free weights learn.
- Q6: no. Capacity is consumed (protected-rank counting applies).
- Q7: exactly, given the label.
- Q8: limited. Later tasks read earlier tasks' weights through the masks.
- Q10: VGG-16 on ImageNet plus fine-grained datasets.
- Q11: label, and a fixed capacity that runs out.

**HAT (Serra et al., ICML 2018) [V, code]**

- Q1: task-conditioned unit gates, a_l^t = σ(s e_l^t), with s annealed from 1/s_max to s_max = 400.
  - Cumulative mask: a^{≤t} = max(a^t, a^{≤t−1}).
  - Gradient conditioning: g'_{l,ij} = [1 − min(a^{≤t}_{l,i}, a^{≤t}_{l−1,j})] g_{l,ij} (`hat.py` `mask_back`).
  - Sparsity regulariser c = 0.75. Plain SGD with no momentum or weight decay, so a zero gradient really is no move.
- Q2: per-task embeddings + weights.
- Q3: task id. Gates are **soft at s_max**: σ(400 e) is not exactly 0 or 1, so protection is approximate.
- Q4: task id (`model.forward(task, images, s=smax)`, multi-head `outputs[t]`).
- Q5: yes, on free units.
- Q6: no growth.
- Q7: approximately, given the label.
- Q8: modest. Later tasks may read frozen units.
- Q10: 8 datasets, AlexNet-like 7.1M params, 10 seeds. Forgetting ratio −0.02 vs EWC −0.08.
- Q11: label; fixed capacity.
- **Key observation:** HAT's gradient rule is the parameter-space twin of a region gate. A unit is writable in
  proportion to 1 − (how much any old task uses it). Replace "task t's embedding" by "a function of the input" and
  you get input-conditioned protection. You then inherit the router problem exactly.

**DEN (Yoon et al., ICLR 2018) [V]**

- Q1: lifelong learning with selective retraining, expansion and splitting.
  - Sparse fit of the new output to the top hidden layer (Eq. 3); BFS selects the subnetwork S; only W_S is retrained
    (Eq. 4).
  - If the loss exceeds τ, k units are added per layer with group sparsity, and unused ones are removed (Eq. 5).
  - Units whose incoming weights drift by more than σ (ρ_i = ||w_i^t − w_i^{t−1}||₂) are duplicated (Eq. 6).
  - Units are timestamped; task t uses only units with stamp ≤ t.
- Q2: weights + timestamps. Q3: binary one-vs-rest tasks; task id.
- Q4: task id (timestamps by task).
- Q5: yes.
- Q6: yes, **triggered by a loss threshold** (the first need-based trigger in a CL method here).
- Q7: approximately. Shared units connected to the new output still move under an ℓ2 penalty.
- Q8: matches single-task learners with 11.9-60.3 % of their capacity.
- Q10: MNIST-Variation, CIFAR-100 (10×10 binary tasks), AWA with 50 tasks on 500-d DeCAF features.
- Q11: label; approximate; no code was linked in the paper.

**Learn to Grow (Li et al., ICML 2019) [V]**

- Q1: per-task NAS over {reuse, adapt (parallel 1×1), new} for each layer (Eq. 5).
  - DARTS relaxation, then argmax.
  - Structure cost R^s = Σ α z (parameter count).
- Q2: the per-task architecture + weights. Q3: a search per task with a validation split.
- Q4: task-specific classifiers on VDD; not stated for permuted MNIST.
- Q5: yes. Q6: yes, every task.
- Q7: "reuse (fixed)" is exact; "tune" is only ℓ2-penalised.
- Q8: VDD average 77.68 with 14.46M params vs independent models 71.70 with 58.96M. Some of that gain is forward
  transfer from reuse.
- Q10: 10-task VDD, ResNet-26.
- Q11: the label; the search space "may grow exponentially".

**MNTDP (Veniat, Denoyer & Ranzato, ICLR 2021) [V]**

- Q1: modular networks with a task-driven prior.
  - Each task adds one new module per block.
  - A path is chosen by REINFORCE (MNTDP-S) or by training all paths and keeping the best (MNTDP-D).
  - The prior is the past task whose path gives the best 5-NN accuracy on new features.
- Q2: frozen modules + per-task paths. Q3: "task descriptors are provided … both during training and test time".
- Q4: task id.
- Q5: new modules learn. Q6: yes, every task.
- Q7: exactly ("by construction, the model does not forget"). Backward transfer is also blocked.
- Q8: positive on CTrL S⁻. On standard streams it "trivially reduces to independent models".
- Q10: 100-task S_long. MNTDP-D accuracy 0.75 at memory 102 vs independent 0.57 at 243.
- Q11: label; per-task growth.

### 1.3 Isolation with *inferred* access (the task-free attempts)

**LMC — Local Module Composition (Ostapenko et al., NeurIPS 2021) [V, code]**

- Q1: modules that each carry a local structural component (an autoencoder or invertible density) that scores
  relevance.
  - γ_m = −L^st(s[f(x;θ_m);φ_m]), w = softmax(γ), x^(l) = Σ_m w_m f(x^(l−1);θ_m) (Eqs. 4-6).
  - A module is added when every module's relevance z-score in a layer exceeds z′ (Eq. 8; code
    `deviation_threshold` 1.5-8).
  - Old modules are frozen.
- Q2: frozen modules + their density models.
- Q3: OOD-separable tasks.
- Q4: no task id for LMC(A). However:
  - The batch-level variant (Eqs. 9-10) assumes a batch shares a task.
  - The code evaluates each task's test loader separately, so test batches are task-pure (D-LITC-2 confirmed).
- Q5: new modules learn. Q6: yes, triggered by novelty.
- Q7: **frozen modules are exact; the composition is not**. Module selection "gets harder with many modules"; LMC
  falls below MNTDP on 100-task streams (63.9 vs 68.9).
- Q8: qualitative module reuse; OOD gain of 24 points on inverted colours.
- Q10: CTrL, 6-100 tasks, small CNNs.
- Q11: the router is a density/OOD test (it fails for overlapping input laws); per-sample accuracy is not reported.

**SEMA (Wang et al., 2024, arXiv 2403.18886) [V]**

- Q1: a frozen ViT-B/16 plus a mixture of adapters in the last 3 blocks.
  - x_out = MLP(x) + Σ_k w_k f_k(x), w = softmax(x W_mix).
  - Each adapter has a representation-descriptor autoencoder.
  - An adapter is added in a layer if all descriptors' z-scored reconstruction errors exceed a threshold during the
    first epoch of a task. At most one adapter per layer per task.
  - Old adapters and descriptors are frozen. Only the new router column trains, but "cannot fully eliminate"
    router drift.
- Q2: adapters, descriptors, router. Q3: a strong frozen pretrained backbone; task boundaries in training.
- Q4: no task id. Per-sample mixture weights; the paper says descriptor routing "can be unreliable for individual
  inputs".
- Q5: **no**. The backbone is frozen; adapters are small.
- Q6: yes, sub-linear (0.55-0.65M added params).
- Q7: adapters exactly; the router approximately.
- Q8: not measured.
- Q10: ImageNet-R/A, VTAB, CIFAR-100 with a ViT.
- Q11: representation learning is outsourced to a frozen pretrained model; the router is unprotected.

### 1.5 Correction after the independent critique (dni/teams/K/A/CRITIQUE.md)

The closest prior art to our CRG is **not** LMC / SEMA. It is:
- **Expert Gate** (Aljundi et al., CVPR 2017, arXiv:1611.06194): one expert per task, label-free per-sample routing
  by per-task autoencoder OOD scores, new expert initialised from the most related old one;
- **CN-DPM** (arXiv:2001.00689): task-free expert growth with a generative gate;
- **Kim et al. 2022** (arXiv:2211.02633): task-id prediction ≡ OOD detection;
- **TPL** (arXiv:2309.15048): task-id prediction with the replay buffer;
- **SupSup** (arXiv:2006.14769): single-image task inference over 2,500 PermutedMNIST tasks.

I did not read or cite these in wave 1.

A nearest-centroid router (one mean image per task) with one fresh column per task beats CRG-D on mix-50:
**0.759 vs 0.675**. On the 100-task mix the same baseline gives 0.773 (§5). Where our certificate binds, it costs
accuracy that the input alone could recover. Where it does not bind, it is idle.

### 1.4 Continual NAS (summary)

LTG and MNTDP above are the instances read in full. RCL (Xu & Zhu 2018, RL controller over per-task width) and
CLEAS (Gao et al. 2020) follow the same pattern: a per-task search, frozen old parameters and a task-conditioned path.
These two were not re-read this session [K].

The common structure is "search the reuse/new decision per task with a validation split, freeze, store a per-task
path". **Search replaces a hand-designed expansion rule. It does not replace the task label at test.**

---------------------------------------------------------------------------------------------------------------------

## 2. Where each method's protection silently depends on the task at test time

| method | exact what? | access path at test | what breaks without the label |
|---|---|---|---|
| PNN | old columns (frozen) | task id → column | nothing selects a column; the forward pass of a newer column still reads old columns, but which output to use is undefined |
| PackNet | weights ∈ masks ≤ t | task id → mask | evaluating with the latest mask (all weights) gives the last task's function, not old ones |
| HAT | approximately the units of old tasks | task id → embedding + head | as PackNet; heads are task-specific |
| DEN | approximately; timestamps | task id → units ≤ t, one-vs-rest heads | timestamps are meaningless without t |
| LTG | reused layers | task path + per-task classifier | as PNN |
| MNTDP | old modules | task descriptor → path | stated by the authors as an assumption |
| LMC | old modules | per-module density relevance; batch-level option; per-task test loaders | per-sample routing on overlapping inputs; degrades with module count |
| SEMA | old adapters | learned softmax router + descriptors | router drift; per-sample unreliability (authors) |
| Net2Net / Morphism / GradMax / NORTH* | nothing after birth | single network | — |

**Reading of the table.** Every exact retention claim in this literature is "exact given the route". For a
task-free learner the route is a statistical test on the input. Its error is bounded below by
theory/ROUTING_IMPOSSIBILITY Thm R1 / Q4: a sum over a pair of at least Δ(1 − TV).

The methods that try to be task-free (LMC, SEMA) give no bound on that error. Their published numbers use task-pure
batches (LMC code) or say per-sample routing is unreliable (SEMA). Our CRG proposal is designed to state a bound
(PROPOSAL_A1). The runs in §5 measure what the route costs.

---------------------------------------------------------------------------------------------------------------------

## 3. What happens when the mechanisms are combined

**(a) Function-preserving birth + read-only dependency closure = an immutable-dependency invariant.**

Combine GradMax / PNN birth (zero fan-out or zero lateral) with PNN / MNTDP freezing (old units never written; new
units only read old activations). Then for **every input x**, every old unit computes exactly what it computed
before. This holds for all x, not just stored samples. It is stronger than null-space protection (F-R-1) and much
stronger than FP initialisation.

What it does *not* give is a protected *output*. The output still has to choose between the old path and the new
path. The invariant moves the whole retention problem into decision (3).

This is the cleanest statement of RQ-A we found:
- **developmental growth with immutable dependencies is exactly a routing problem;**
- the network's *knowledge* is never destroyed;
- only its *access* to that knowledge can fail.

The forgetting that remains is "access forgetting" (FORGETTING_TAXONOMY family C), and it is bounded by information,
not by optimisation.

**(b) HAT-style gradient gating with an input-conditioned gate instead of a task embedding.**

HAT's rule g' = (1 − min(a_i, a_j)) g becomes g' = (1 − p(x ∈ old region)) g. This is the same object as our gate
g(x) in f_new = (1 − g) f_old + g z_new, but on parameters instead of outputs.

Output gating is strictly better for a guarantee:
- a parameter gate protects a weight;
- shared weights feed every input, so a protected weight with a moved neighbour still changes old outputs;
- an output gate that is exactly 0 on a region gives f_new = f_old there **bitwise**.

Our runs confirm the bitwise claim: maximum |Δp| over protected inputs = 0.0 in every run (§5).

**(c) LMC / SEMA novelty-triggered growth + a density router + frozen modules.**

This is the closest prior art to our CRG. The combination is "growth when nothing explains the input". Its failure is
predictable from §2: a density or reconstruction score fitted to old data alone (one-class) cannot exclude a new
regime whose inputs are typical under the old density.

We measured this directly [EMP-A, diag/region_sep.py]:
- **PPCA (k = 10-150) and class-conditional feature Mahalanobis regions with 99 % conformal coverage still contain
  64-96 % of a 45-90°-rotated task's inputs, and 93-98 % at 180°**, while separating a pixel permutation almost
  perfectly (0-14 % inside).
- The column trained on the old task is only 16-27 % accurate on those rotated inputs. So one-class protection blocks
  acquisition exactly where the old function is wrong.

A *discriminative* test trained at growth time (new data vs a small buffer of old inputs) separates far better. But it
needs episodic memory, so it must be compared against replay at equal memory.

**(d) NORTH* / GradMax triggers + an immutable closure = need-based growth with a principled "where/how".**

With old units frozen, the only free directions for a new task are new units. GradMax's objective, restricted to
new-task data with old weights fixed, is the natural growth rule:
- grow where ||E_new[∂L/∂z h^T]|| projected onto directions no free unit can absorb is large;
- initialise the fan-out by its top singular vectors;
- stop growing when the residual singular values fall below NORTH*'s threshold.

This turns "measured capacity saturation" into an operational trigger that needs no task boundary. A boundary-free
version runs on a sliding window of incoming data. We did not run this. Our CRG uses the simpler usefulness rule
"keep a column only if it raises held-out accuracy by ≥ 1 point", which addresses F-R-3 (growth without a
usefulness criterion).

**(e) Isolation + replay (the combination the literature mostly avoids).**

MNTDP blocks backward transfer by construction. Our runs show what that costs on *compatible* regimes:
- on rotated-MNIST tasks, a single 89k-parameter MLP with replay at equal memory reaches 0.802 final accuracy;
- our isolation-and-route model reaches 0.627.

On *incompatible-capacity* regimes (permutations), the order reverses: 0.838 vs 0.778.

The combination the evidence points to:
- a shared plastic trunk trained with replay for regimes that agree;
- isolated, gated growth only where interference is measured (PROPOSAL_A1 §8, H-A3).

Nobody in the reviewed set does this conditionally. DEN's split rule (duplicate a unit when its drift exceeds σ) is
the closest, but it is task-labelled and per unit.

**(f) What none of the combinations gives.** A representation that keeps *improving its old capabilities*:
- isolation freezes them;
- sharing with replay improves them, but without a guarantee.

The best-of-both object is "backward transfer with a certificate": a new computation may take over an old region
only if it is certified at least as good there. That requires held-out old-task evidence, i.e. memory. It is the one
place where we think a new mechanism is needed (PROPOSAL_A1 §8).

---------------------------------------------------------------------------------------------------------------------

## 4. Contradicting evidence we take seriously

1. **Width and scale alone reduce forgetting.** Mirzadeh et al. 2022; Ramasesh et al.; Lin et al. ICML 2023
   (lit/CONSOLIDATED_REVIEW Q2). An "equally large static network with replay" is therefore the right competitor for
   any growth claim (H-F1). We ran it (§5).
2. **Replay is the empirical frontier at every scale** (lit review §1.3). In our 50-task stream, replay at equal memory
   beats our isolation model overall. §5 reports it in full.
3. **MNTDP's own authors**: on standard streams their method "trivially reduces to independent models". In our runs
   PNN with an oracle label shows no forward transfer at 1,000 examples per task. Isolation's reuse benefit is a
   low-data effect, if it exists at all.
4. **LMC < MNTDP on long streams.** Task-free routing gets worse as modules accumulate. Our coverage diagnostic (the
   fraction of an old task's inputs still fully protected) falls to 0.61 for the worst task after 50 tasks (§5).

---------------------------------------------------------------------------------------------------------------------

## 5. Our discovery evidence so far (validation data, seed 0; full tables and run ids in PROPOSAL_A1.md §7)

On 50-task mnist_shift (25 permutations, 25 rotations, one shared 10-way head, no task id at test):

| arm | final avg | perm | rot | avg / worst forgetting | total / active params |
|---|---|---|---|---|---|
| replay, MLP 90k, 5,000 images (equal bytes) | 0.790 | 0.778 | 0.802 | 0.077 / 0.21 | 0.09M / 0.09M |
| **replay, MLP 8.0M (equal params), same buffer** | **0.866** | 0.850 | **0.881** | 0.046 / 0.17 | 8.0M / 8.0M |
| PNN, ORACLE task id | 0.876 | 0.875 | 0.876 | 0 / 0 | 16.7M / 0.33M |
| CRG-D v2 (certified, Σα ≤ 0.01) | 0.675 | **0.863** | 0.486 | **0.002 / 0.025** | 6.7M / 1.7M |
| CRG-D v3 (+ certified takeover) | 0.771 | 0.855 | 0.686 | 0.017 / 0.175 | 7.9M / 1.2M |

What this says about the combinations in §3:

0. **Correction (critique):** the stated budget Σα ≤ 0.01 was really ≈ 0.020 (max-score fallback). Statements
   below about "the information bound" are upper-bound arguments only: no TV was estimated.
1. **(a) + (b) work exactly as the theory says.**
   - Read-only closures plus output gates give bitwise-preserved old behaviour on a region, with no label.
   - Measured average forgetting on *unseen* old inputs is 0.002, below the conformal budget of 0.01.
   - On separable regimes it acquires at 0.99 of a fresh learner.
   - On permutations it matches the params-matched dense model with replay (0.863 vs 0.850) at about 1/5 of the
     active parameters and 1/20 of its forgetting.
2. **The router price is the whole story on overlapping regimes.** Rotations lose 0.38-0.40 of accuracy against
   both replay arms, because the certified gate must leave ≥ 1 − α − TV of a new rotation's inputs to the old
   function (PROPOSAL_A1 Prop. 3).
   - The params-matched dense network with replay wins the mixed stream by 0.19.
   - It also comes within 0.01 of oracle-routed PNN.
   - **Replay plus width remains the frontier.** Our construction moves the frontier only on the retention axis
     (0.002 vs 0.046) and the active-compute axis.
3. **Where capacity binds and regimes are separable, certified growth wins at equal active compute.**
   - On 100 permutation tasks, CRG-D v2 reaches 0.861 with forgetting 0.002, versus 0.809 for a dense
     1.8M-parameter MLP with equal-byte replay (forgetting 0.084) and 0.811 for a 3.3M one. Seed 1 replicates:
     0.862 vs 0.807.
   - The cost is 16.9M total parameters and 2.9M active (gate evaluation grows with the number of columns).
4. **On natural-image class-incremental learning the certificate cannot be paid.** On split CIFAR-100 the certified
   gate almost never opens (acquisition 0.042). Even a discriminator that sees all old data certifies only 17-29 % of
   new-class images at α = 0.01. Replay at equal memory wins (0.144 vs 0.040).
5. **Read-only laterals are not reuse here.** There is no forward transfer at 200 or 1,000 examples per task; PNN
   with an oracle label gains +0.01. "New pathways reuse old ones" did not happen measurably on these streams.
6. **(e) is needed, but the obvious version fails.** A plastic replay trunk under certified columns, with an
   immediate-gain growth rule, never grows: 2 columns in 50 tasks, ending at 0.840 vs 0.866. Growth for retention has
   to be triggered by measured future interference.
7. **Certified takeover (the other half of (e)).** The only mechanism here giving backward transfer, recovers 0.20 on rotations
   but leaks (worst-task forgetting 0.175). An honest certificate needs more held-out evidence than 50 points per
   task.

## 6. Answer to RQ-A as of this session

- **Can a network develop without overwriting existing intelligence?** Yes, for its *knowledge*: immutable dependency
  closures are trivial and exact. For its *behaviour without a task label*: yes on an input region, certified on
  unseen inputs (bitwise on the region, ≥ 1 − α coverage). The price is acquisition on every new regime whose input
  law overlaps the protected region. That price is information-theoretic, not an engineering gap, whenever the
  overlap is real (Prop. 3). On CIFAR from scratch it is mostly the representation, not memory: a discriminator given
  all old data still certifies only 17-29 % of new-class images at α = 0.01.
- **Do new pathways reuse old ones and compose into new functions?** Not measurably. PNN with oracle routing has
  plasticity 1.005 at 1,000 examples per task and +0.010 at 200; read-only laterals inside CRG give nothing
  (PROPOSAL_A1 §7.4). Composition into previously impossible functions was not demonstrated by any arm.
- **Invariant stronger than function-preserving initialisation?** Yes: "g ≡ 0 on a conformal region, closure
  immutable". It is stronger than null-space protection (which covers samples, not regions) and it holds for the
  whole later training.
- **Is it the best route to the objective?** Only for separable regimes where capacity binds. There it beats dense +
  replay at equal active compute (0.861 vs 0.809, 100 tasks) with certified retention. Everywhere else, replay plus
  width is the frontier. The next test is interference-triggered growth on a plastic trunk (PROPOSAL_A1 §9.1).
