# LIT-C: Modular isolation and expansion, persistent plasticity, continual RL and world models

Team LIT-C, 2026-12-08. Covers DIRECTIVE Part 1 §3 "Architectural isolation and expansion", "Persistent
plasticity", "Continual reinforcement learning and world models" (including causal mechanisms), Part 2's
modular-intelligence, persistent-plasticity and continual-RL teams, and the matching repositories (§4).

Machine-readable outputs:
- `kb/papers_C.jsonl`: 100 records, all `verified: true`. Each record carries three extra fields: `growth_scales_with`, `routing` and `plasticity_metrics`. A `read_depth` field states how deeply the paper was read.
- `kb/repos_C.jsonl`: 6 repositories with commit SHAs.
- Claims `C-LITC-1..15`, open questions `Q-LITC-1..7` and disagreements `D-LITC-1..3` are in `kb/`.

Evidence tags follow README rule 5. "[HYP] LIT-C" marks this team's own reading or critique that no experiment has
checked yet.

---------------------------------------------------------------------------------------------------------------

## 0. Method and coverage

**Verification.**
- Every arXiv item was checked against the arXiv API: title, authors, date, and the comment / journal-ref fields.
- Venues were checked with the Semantic Scholar batch API. PMLR volume indexes were used for CoLLAs 2022/2023/2024 (v199/v232/v274).
- Crossref was used for Nature 632:768-774 (Dohare et al.). The PMLR v306 page was used for CoPE (ICML 2026).
- Full PDF text was retrieved for 41 papers and searched for method, assumption and experiment passages.
- Read end-to-end, including appendices and proofs:
  - the ICML 2025 Online-Agent paper;
  - CoPE (ICML 2026);
  - the Losse paper;
  - the main method and experiment sections of about 14 further papers.
- Each record's `read_depth` field says which level applies.

**Citation traversal.** Semantic Scholar forward citations were run on three papers:
- OA, arXiv 2507.09177: 19 citing papers;
- Losse, arXiv 2401.13034;
- LMC, arXiv 2111.07736.

This added the 2025 CRL survey, DRAGO, FAME (ICLR 2026), "Before We Adapt", "CRL is an integration problem",
Kim 2023 and Pfeiffer 2023.

**Ambiguous or not found:**
- **"CoPE"** may mean either of two different papers (§2.5):
  - *Continual Probe-guided Expansion* (ICML 2026). This is the most likely referent, since the directive pairs it with "probe-guided expansion approaches".
  - *Continual Prototype Evolution* (ICCV 2021).
  - "CoPE" is also the name of an unrelated position-encoding paper. That one was not recorded.
- **"A Survey of Continual Reinforcement Learning"** matches the title of Pan et al. 2025 (arXiv 2506.21872) exactly. Khetarpal et al. (JAIR 2022) is titled "Towards Continual RL: A Review and Perspectives". Both are recorded.
- **"Kumar et al."** names two different first authors:
  - Aviral Kumar et al., ICLR 2021: implicit under-parameterisation;
  - Saurabh Kumar, Marklund & Van Roy, CoLLAs 2024: regenerative regularisation (L2 Init).
- **No official code for the OA agent or for Losse.** `sail-sg/ContinualBench` contains only the environment. GitHub search and web search found no agent release.
- **The CoPE (ICML 2026) code** at `github.com/wz7in/COPE` is cited in the PDF. GitHub rate-limiting stopped us from verifying it.
- **The Nature full text** of Dohare et al. could not be fetched (login redirect). Its content was read from arXiv v3, which lacks the Nature CIFAR-100 and RL sections. The official repo covers those sections.
- **OpenReview** was blocked by a challenge page.

---------------------------------------------------------------------------------------------------------------

## 1. The question this literature answers for CAM

The directive asks for an architecture with three properties:
1. Old capabilities are exactly or provably retained.
2. Plasticity persists.
3. Growth tracks the number of independent mechanisms rather than the number of tasks.

The three literatures reviewed here each solve one of these, and each solution undermines one of the others:

| family | retention mechanism | what it breaks |
|---|---|---|
| structural isolation (PNN, PackNet, HAT, SupSup, CSP) | parameters of old tasks frozen | needs routing (usually oracle task id); growth or capacity use is per task |
| task-agnostic modular routing (Expert Gate, LMC, MoE-Adapters, CoPE, CN-DPM) | frozen experts plus a learned selector | retention reduces to OOD-detection accuracy (Kim et al. 2022); accuracy drops on long streams (LMC) |
| plasticity remedies (CBP, ReDo, S&P, L2 Init, LayerNorm+WD, resets) | none: they restore trainability | they re-initialise or regularise toward init, which erases old function unless restricted to unprotected capacity |
| replay-based CRL (CLEAR, Continual-Dreamer) | episodic buffer | retention is episodic, not parametric; interference when the reward changes on the same states |
| analytic world model + planning (Losse/OA) | sufficient statistics of a convex objective: the "joint-training" solution on all past data | fixed random features (expressivity); O(D²) memory; conflicting dynamics are averaged, not separated; the reward function must be given |

---------------------------------------------------------------------------------------------------------------

## 2. Synthesis by mechanism

### 2.1 Structural isolation: when it is exact, and what it assumes

**PNN, PackNet, HAT and PathNet** freeze the parameters that earlier tasks use.
- With the task id supplied at test and all inputs/dependencies fixed, old-task outputs are exactly preserved. This is a structural argument, not an empirical one. [PR] arXiv 1606.04671, 1711.05769, 1801.01423.
- The official PackNet code makes this exact only because it freezes biases and keeps BatchNorm in eval mode with ImageNet statistics. With `--train_bn` the BN parameters are shared and would drift, and no per-task BN storage exists. [CODE packnet prune.py:85-89, networks.py:117-125@7b6032c]
- This is the directive's point that "protected pathways must include normalisation statistics".

**SupSup** (NeurIPS 2020) keeps a random backbone fixed and stores one binary mask per task.
- It reports the scenarios separately:
  - GG: task id at train and test;
  - GN: task id at train only, inferred at test by one-shot entropy-gradient inference over superimposed masks, up to 2,500 permuted-MNIST tasks;
  - NN: no task id at all.
- [EMP-src] arXiv 2006.14769.
- **Main result:** exact retention plus learned routing is possible, but routing is the failure point. Entropy-based task inference degrades when tasks are similar.

**CSP** (ICLR 2023) stores each task's policy as a convex combination of "anchor" parameter vectors.
- It keeps a new anchor only if the extended subspace beats the old one.
- Result: no forgetting and growth sub-linear in the number of tasks over 18 Brax / Continual World scenarios. [EMP-src] arXiv 2211.10445.
- But the task's α must be supplied at test.
- **CompoNet** (ICML 2024) grows linearly by design (one module per task). [EMP-src] arXiv 2506.14811.

**Consequence for CAM** (directive §7, "formal retention invariant"):
- An isolated pathway retains exactly only if its whole closure is fixed. The closure includes:
  - inputs and preprocessing;
  - normalisation statistics;
  - the routing decision;
  - the numerical environment (see RET-G claims C-RETG-9..12).
- Every isolation paper above takes the routing decision from an oracle. The retention claim therefore moves into the router.

### 2.2 Growth laws and expansion triggers: tasks vs mechanisms

| method | expansion trigger | growth in practice | task id at test? | reported numbers use task id? |
|---|---|---|---|---|
| PNN | every task | 1 column/task, quadratic laterals | yes | yes |
| DEN | current-task loss above threshold | per task (adaptive) | yes | yes |
| MNTDP | path search per task, new module only if useful | sub-linear in tasks | yes (stored path) | yes |
| LMC | all modules in a layer flag outlier (z-score of structural loss) | sub-linear on CTrL; far fewer modules than the oracle baseline on 30/100 tasks, but lower accuracy | no (LMC(A)); task boundaries at train | paper: both reported; official README S-long/S-long30/OOD configs use task id at test [CODE LMC@7b84bb6] |
| SEMA (CVPR 2025) | per-layer distribution-shift detector | adaptive | no | metadata level only |
| CoPE (ICML 2026) | probe experts recruited above mean − 0.8·std activation | per task: router + VAE + experts in 50–84 % of layers | no (VAE task locator) | no (PTL used); boundaries at train |
| Lifelong-MoE | each new data distribution | a few experts per distribution, constant FLOPs | no | no |
| CN-DPM / CURL / Nagabandi CRP | DP/CRP novelty of poorly explained samples | per discovered mode | no | no |
| Mendez & Eaton 2021 | component dropout after assimilation shows benefit | components only when needed | yes (per-task structure) | yes |
| Mendez et al. 2022 (RL) | known compositional graph | bounded by graph nodes (mechanisms) | structure given | yes |
| CSP | anchor kept only if it improves | sub-linear | yes (α per task) | yes |
| Li et al. 2025 MoE theory | none (fixed M experts) | none; experts specialise to the N ground-truth models | no | n/a |

Synthesis:
- **[HYP] LIT-C:** growth that provably tracks mechanisms rather than tasks appears only where the mechanism structure is supplied, either through a known graph (Mendez 2022) or a generative assumption of N recurring models (Li et al. 2025).
- Every learned trigger is a novelty or OOD test on the current input distribution:
  - reconstruction z-score (LMC);
  - probe recruitment (CoPE);
  - DP likelihood (CN-DPM);
  - loss threshold (DEN).
- None of them identifies which mechanism changed.
- The sparse-mechanism-shift view (§2.7) says that is the quantity growth should be indexed by.
- A CAM growth trigger should therefore be per factor: for each output factor j of `s'[j] = f_j(parents_j, a)`, test whether f_j still explains the data. Q-LITC-4 asks this.

### 2.3 Routing: the hidden failure point

- **Theory: task-agnostic routing is OOD detection.** [THM-src] Kim et al. NeurIPS 2022 (arXiv 2211.02633) show that class-incremental learning splits into within-task prediction and task-id prediction, and that task-id prediction is equivalent to OOD detection. Kim et al. ICML 2023 build on this.
- **Theory: a continually trained router does not converge.** [THM-src] Li, Lin & Duan (ICLR 2025, arXiv 2406.16437) model tasks drawn from N fixed linear models. The MoE gating network must stop updating after O(M) rounds for the system to converge, and adding experts lengthens convergence.
  - This sits uneasily with Abel et al.'s definition (NeurIPS 2023): CRL is the setting where the best agents never stop learning.
  - **[HYP] LIT-C:** a protocol that freezes old routes and creates new routes only for inputs rejected by every existing route matches both. This is Q-LITC-5.
- **Practice: reconstruction/density routers.** Most task-agnostic routers score how well an input fits each stored task:
  - Expert Gate: autoencoders;
  - MoE-Adapters' DDAS: autoencoders;
  - LMC: per-module autoencoders;
  - CoPE: per-task VAEs;
  - CN-DPM: generative components.
  - All inherit the known weaknesses of density-based OOD detection.
- **Implicit task information in reported "task-agnostic" numbers:**
  - L2P's released configs select prompts by majority vote over a test batch drawn from one task (`batchwise_prompt=True`). They also mask other tasks' logits at training. [CODE l2p prompt.py:211-216, train_continual.py:272-282@dd8836e]
  - LMC computes its outlier z-score on batch means. [CODE LMC_components.py:324@7b84bb6]
  - Both assume task-pure batches. D-LITC-2 and D-LITC-3 record this.
  - **For CAM:** every routing evaluation must use batch size 1 or shuffled mixed-task batches, and must report routing accuracy (directive §15) next to accuracy.

### 2.4 Compositional lifelong learning (Mendez & Eaton line)

**Mendez & Eaton, ICLR 2021** (arXiv 2007.07732) split each new task into two stages:
1. **Assimilation.** Learn only the task's structure s(t) over frozen components M.
2. **Accommodation.** Only then adapt the components (with ER/EWC/NFT), or add components via component dropout.

The first tasks are trained jointly to initialise reusable components. [EMP-src] Separating the two stages improves
stability and forward transfer across linear, soft-layer-ordering and soft-gating instantiations.

**Follow-ups:**
- **LPG-FTW** (NeurIPS 2020): shared dictionary × per-task codes for policy gradient.
- **Modular lifelong RL** (ICLR 2022): neural modules arranged by a compositional problem graph; old tasks retained by batch RL on replayed data.
- **CompoSuite** (CoLLAs 2022): 256 robot × object × obstacle × objective tasks.
- **TMLR survey** (2023).

**[HYP] LIT-C — why this is the most directly useful template for CAM:**
- Its first step is "try to explain the new task with existing mechanisms". This is the cheapest falsifiable test of "is a new mechanism needed?".
- It is the same idea as CoPE's "try-before-you-buy" probe, at the component level.
- Its limitation: task identity is needed to store s(t).

### 2.5 Sparse mixture-of-experts continual learning (vision, VLM, LLM, RL), and "CoPE"

**Main MoE-CL papers:**
- **Lifelong-MoE** (ICML 2023): for each new pretraining distribution, add experts and gate dimensions, freeze old experts and gates, and apply output-level regularisation to shared layers. Compute stays constant. [EMP-src] 19 downstream NLP tasks.
- **MoE-Adapters4CL** (CVPR 2024): frozen CLIP, MoE adapters with task-specific routers and activate-freeze, and DDAS autoencoders that send OOD inputs to the untouched CLIP to keep zero-shot ability.
- **SEED** (ICLR 2024): a fixed number of experts. Each new task fine-tunes only one expert, chosen by the similarity of per-class Gaussian distributions, so growth is bounded.
- **MoE ⇄ prompting** (NeurIPS 2024): prefix prompts equal new experts in attention-as-MoE.
- **SEMA** (CVPR 2025): self-expanding adapters triggered by distribution-shift detectors.
- **MoRAM** (ICML 2026 per arXiv comment): rank-1 LoRA "associative-memory" experts with self-activation instead of a router.
- **SEE** (ACL 2025): one LoRA expert per task with self-routing.
- **CoIN** (NeurIPS 2024): the multimodal-LLM continual instruction-tuning benchmark.

**"CoPE" — two different papers share the name.**

1. **CoPE: Continual Probe-guided Expansion for Large Vision-Language Models** — Wang, Zhao, Sun, …, Hu, Guo, Huang, Liu. ICML 2026, PMLR 306 (`proceedings.mlr.press/v306/wang26le`). Preprint: LLaVA-CMoE, arXiv 2503.21227.

   Probe step, for each new task:
   - Add probe experts to every MoE layer, initialised to the mean of the old experts, with a probe router initialised from the previous task's router.
   - Train only the probes, on a probe-train split, with old experts frozen.
   - On a held-out split, measure expert activation frequencies.
   - Expand a layer, adding N_s new experts initialised from the most-activated probe, only where the probes exceed mean − 0.8·std.
   - Then fine-tune on the whole task with old experts frozen.

   Probabilistic Task Locator:
   - One VAE per task on hidden features.
   - A "primitive bank" stores each task's mean and std of reconstruction probability.
   - At test the best-matching task's frozen router and experts are used.

   Results [EMP-src] on CoIN, 8 tasks:
   - Last mean 59.23, BWT −3.58, against SEFE 58.57/−10.45 and O-LoRA 51.87/−17.43.
   - Probe-chosen layers beat random layers by about 3–4 % at equal budget.
   - Matches every-layer expansion with about 60 % of the added parameters (per-task ratio 0.5–0.84).

   Limitations:
   - Still task-indexed: one router and one VAE per task.
   - Needs boundaries.
   - Only 8 tasks.
   - The number of experts per expansion is a hyper-parameter.
   - Code not verified.

2. **Continual Prototype Evolution** — De Lange & Tuytelaars, ICCV 2021. A task-free online learner: momentum-updated class prototypes in a shared latent space, a pseudo-prototypical proxy loss, and a class-balanced replay memory. It does no expansion. It is relevant as a task-free prototype head on drifting features (directive architecture D).

**MoE in RL as a plasticity aid:**
- Obando-Ceron et al. (ICML 2024) and Willi et al. (RLJ 2024): MoE layers reduce dormant neurons and help under non-stationarity.
- **[HYP] LIT-C:** sparse experts may serve both retention and plasticity, but no paper reviewed tests protected and renewable experts in the same network.

### 2.6 Persistent plasticity

**The phenomenon.**
- **Dohare et al. (Nature 2024)** show it at scale. [EMP-src] arXiv v3:
  - Continual ImageNet, 2,000 binary tasks: accuracy falls from 89 % to 77 % (about linear-network level).
  - Online Permuted MNIST, 800 tasks × 60k examples, batch size 1, single pass: up to 25 % dead units, growing weight magnitude, falling effective rank.
  - Partly mitigated by L2 and Shrink-and-Perturb, not by dropout, BatchNorm or Adam.
  - Avoided by continual backpropagation (CBP).
  - The Nature version adds class-incremental CIFAR-100 and PPO on Ant with changing friction.
- **Abbas et al. (CoLLAs 2023)** show the same in CRL: Rainbow/DQN cycling through 5–10 Atari games or game modes, up to 2 billion frames. Each revisit performs worse than a fresh agent; the activation footprint gets sparser and gradients shrink. CReLU mitigates this.
- **Nikishin et al. (ICML 2022)**, the primacy bias: deep RL over-fits early data. Resets plus a kept replay buffer fix it, so retention is episodic.
- **Aviral Kumar et al. (ICLR 2021)**, implicit under-parameterisation: bootstrapped targets collapse srank_0.01 of value features. [THM-src] Analysis in a simplified model.
- **Lyle et al.:**
  - 2022: capacity loss, measured by fitting random targets; remedy InFeR.
  - 2023: plasticity loss tracks curvature, not saturated units.
  - 2024 (CoLLAs): several independent mechanisms — preactivation shift, target magnitude, parameter-norm growth — share a degenerate empirical NTK; LayerNorm + weight decay is robust.
  - NeurIPS 2024: LayerNorm + norm growth gives a decaying effective learning rate; remedy NaP.

**CBP as implemented** (official code, [CODE lop/algos/gnt.py@3138c55]):
- For each hidden unit, keep a running utility with decay η = 0.99 and Adam-style bias correction.
- Main configs use "adaptable contribution" = mean|w_out| · mean|h − f̂| / mean|w_in|.
- Units older than the maturity threshold are eligible; ρ × eligible units are replaced per step, with fractions accumulated.
- New incoming weights ~ U(±gain·√(3/fan_in)); outgoing weights set to 0. The unit's mean contribution is moved into the next layer's bias, and Adam state is reset.
- **Code caveats found:**
  - slowly-changing-regression runs use maturity 10, not the configured 100 (key mismatch);
  - the repo's "stable rank" is srank_0.01;
  - the default data config resamples all 15 slow bits.

**ReDo** (Sokar et al., ICML 2023):
- τ-dormant score s_i = E|h_i| / mean_k E|h_k| within a layer.
- Dormant units get incoming weights re-initialised and outgoing weights zeroed, so with τ = 0 the network output is unchanged at recycle time.

**Other regenerative methods:**
- Shrink-and-Perturb: θ ← λθ + N(0, σ²) (NeurIPS 2020).
- L2 Init: regularise toward the initial parameters (CoLLAs 2024).
- Hare & Tortoise (ICML 2024).
- Soft reset with a learned OU drift (NeurIPS 2024).
- UPGD (ICLR 2024): protects useful units and perturbs the rest.
- Plasticity injection (NeurIPS 2023): function-preserving at insertion, same trainable-parameter count.
- Parseval regularisation (NeurIPS 2024).
- Juliani & Ash (NeurIPS 2024): only "regenerative" methods reliably help on-policy.
- Stream-X (arXiv 2024): replay-free streaming deep RL now works with normalisation plus bounded updates.

**Plasticity metrics used in this literature** (directive §10). No single metric suffices (C-LITC-13):

| metric | definition | source |
|---|---|---|
| % dead units | ReLU unit inactive on all of a sample | Dohare 2024 |
| τ-dormant fraction | s_i ≤ τ, s normalised by the layer mean | Sokar 2023 |
| effective rank | exp(entropy of normalised singular values), over 2,000 samples | Dohare 2024 (Roy & Vetterli) |
| srank_δ | min k with top-k σ reaching (1−δ) of Σσ, δ = 0.01 | A. Kumar 2021 (called "stable rank" in the LoP repo) |
| mean \|w\|, parameter norm | | Dohare 2024; Lyle 2024 |
| gradient norms ℓ2/ℓ1/ℓ0, activation ℓ0 footprint | | Abbas 2023 |
| preactivation mean/var, target magnitude, empirical-NTK conditioning | | Lyle 2024 |
| curvature directions / Hessian rank | | Lewandowski 2023; Lyle 2023 |
| capacity to fit random targets | | Lyle 2022 |
| performance on revisit vs fresh agent | | Abbas 2023 |
| fresh-task adaptation speed / learning-curve AUC | | directive §10; Dohare online accuracy |

**[HYP] LIT-C — the decisive interaction with retention.**
- Every effective plasticity remedy works by moving parameters toward a fresh state: reinitialise, shrink, or pull to init.
- That is the opposite of protection.
- The only designs reviewed that separate the two act per unit (UPGD's utility weighting; CBP's utility and maturity) or per parameter set (plasticity injection).
- None of them uses a utility that counts old tasks, so recycled units can hold knowledge that is unused now but needed later.
- For CAM, recycling must be restricted to declared renewable capacity, per directive §10.

### 2.7 Continual RL and world models

**Definitions.**
- Khetarpal et al. (JAIR 2022) give the non-stationary-MDP formulation and taxonomy.
- Abel et al. (NeurIPS 2023) define CRL as the setting where all best agents never stop their implicit search, using the "generates" and "reaches" operators.
- Pan et al. (2025) survey CRL methods by knowledge storage and transfer.
- Meinert et al. (2026) argue that no evaluation yet shows the CRL desiderata together in one agent without task structure or resets.

**Model-free CRL:**
- **CLEAR** (NeurIPS 2019): IMPALA + V-trace, 50-50 new/replay, behavioural-cloning losses on replay. Task-agnostic, but retention is in the buffer.
- **Policy Consolidation** (ICML 2019): a cascade of hidden policies at increasing timescales, coupled by KL terms (Benna-Fusi inspired). No task boundaries needed.
- **Progress & Compress** (ICML 2018).
- **Continual World** (NeurIPS 2021), CW10/CW20 on Meta-World v1 with SAC at 1M steps/task. Results [EMP-src] Table 1:

  | method | performance | forgetting | forward transfer |
  |---|---|---|---|
  | PackNet | 0.80 | 0.00 | 0.19 |
  | EWC | 0.60 | | |
  | Fine-tuning | 0.05 | 0.73 | |
  | Perfect Memory | 0.12 | | |

  - Reference transfer RT = 0.46 is unreached.
  - These numbers use a one-hot task id and separate heads.
  - ClonEx-SAC (Wołczyk et al., NeurIPS 2022) later reached 87 % vs PackNet's 80 %, still task-aware [EMP-src].
- **CoTASP** (ICML 2023): sparse prompting.
- **CompoNet** (ICML 2024).
- **CSP** (ICLR 2023).
- **Fine-tuning forgets via changed visitation** (Wołczyk ICML 2024).

**Model-based CRL:**
- **HyperCRL** (ICRA 2021): task-conditioned hypernetwork dynamics; task id needed.
- **Nagabandi et al.** (ICLR 2019): CRP mixture of dynamics models; growth per discovered dynamics mode.
- **Continual-Dreamer** (Kessler et al., CoLLAs 2023): DreamerV2 + Plan2Explore with a persistent reservoir buffer and 50:50 sampling on Minigrid/Minihack. Task-agnostic. Retention is the buffer, and interference appears when only the goal changes.
- **DRAGO** (2025): generative rehearsal plus revisiting exploration for reward-only task changes.
- **Losse** (ICLR 2024) and **OA** (ICML 2025): §3.
- **Successor features + GPI** (NeurIPS 2017, ICML 2018):
  - Separate dynamics-dependent ψ from a per-task reward vector w.
  - [THM-src] GPI is never worse than the best stored policy.
  - Bounds hold for rewards linear in φ.
  - Growth is per stored policy.

**[HYP] LIT-C — what this means for CAM.**
- OA (fixed dynamics, reward given) and SF/GPI (rewards linear in features) both put shareable knowledge in a reward-independent dynamics component and keep task specifics in the reward.
- Kessler et al.'s interference finding (same states, different reward) and OA's Figure 1 (task-indexed dynamics conflict) show what goes wrong when this separation is missing.

### 2.8 Causal and compositional mechanisms

**Principles.**
- The independent-causal-mechanisms principle and the sparse-mechanism-shift (SMS) hypothesis: Schölkopf et al., Proc. IEEE 2021.
- Operationalisations:
  - Bengio et al., ICLR 2020: adaptation speed identifies the correct factorisation. [THM-src] Two-variable case.
  - Perry, von Kügelgen & Schölkopf, NeurIPS 2022: the true graph minimises the number of shifted mechanisms across environments.
  - Invariant prediction: Peters et al., JRSS-B 2016, with [THM-src] confidence guarantees.
  - IRM: arXiv 2019.

**Architectures with mechanism-indexed modules:**
- **Parascandolo et al.** (ICML 2018): competing experts specialise, without labels, to independent inverse mechanisms on transformed MNIST/Omniglot.
- **RIMs** (ICLR 2021): sparse, competitively activated recurrent mechanisms.
- **Neural Production Systems** (NeurIPS 2021): rules bound to object slots.
- **C-SWM** (ICLR 2020): object-factored GNN transitions.
- **CDL** (ICML 2022): per-variable dynamics with CMI-tested parents — exactly `s'[j] = f_j(parents_j, a)` — and a task-independent abstraction.
- **CoDA** (NeurIPS 2020): counterfactual augmentation from local factorisation.
- **AdaRL** (ICLR 2022): low-dimensional per-domain change factors.
- **Causal Action Influence** (NeurIPS 2021).

**[HYP] LIT-C.** Under SMS, a new task changes few mechanisms. A per-factor change test is then the principled growth trigger:
- CDL-style parent tests;
- Bengio-style adaptation speed;
- Perry-style shift counting.

None of these papers runs a continual stream with growth accounting. That experiment is open for CAM's Stage 5–6 environments.

---------------------------------------------------------------------------------------------------------------

## 3. "Continual Reinforcement Learning by Planning with Online World Models" (ICML 2025)

**Identity.**
- Authors: Zichen Liu* and Guoji Fu* (equal contribution), Chao Du, Wee Sun Lee, Min Lin. Sea AI Lab and National University of Singapore.
- Venue: ICML 2025 spotlight, PMLR 267:38397-38423. arXiv 2507.09177.
- Code: environment only, at `github.com/sail-sg/ContinualBench`. The agent was built on mbrl-lib v0.2.0 and is not released.

**Setting** [EMP-src]:
- A sequence of MDPs sharing state/action spaces and one unified dynamics P^u.
- Tasks differ in reward R_τ and initial distribution ρ_τ.
- The reward function is given to the agent and switched at task changes.
- No boundary is given to world-model learning.
- Objective: J_T = mean over tasks seen so far.

**Algorithm (OA)** [EMP-src] Sec. 4, App. A:
- **Model.** x = [s, a], y = s' − s, ŷ = φ(x)ᵀW.
- **φ = Losse.**
  - σ(Px) with P ~ N(0, I/(S+A)), sigmoid;
  - each coordinate pair is soft-binned on a 2-D grid with Λ = 9 bins per axis, using the 4 corner weights;
  - κ = 300 grids.
  - So D = 300·81 = 24,300 features, with at most 4·300 = 1,200 non-zero.
- **FTL target.** W(t) = argmin ‖Φ_{t−1}W − Y_{t−1}‖²_F + (1/λ)‖W‖²_F, with 1/λ = 0.005. This is ridge regression on all past transitions.
- **Statistics.** A ← A + φφᵀ and B ← B + φyᵀ, updated on the active block only.
- **Per-step sparse update** (Fig. 7, line 7): W_s ← (A_ss + I/λ)⁻¹(B_s − A_{s,s̄}W_{s̄}), on the active index set s of the previous input.
- **Planner.** CEM with shift-initialisation, colored noise and elite memory (iCEM style): N = 150, H = 15, 3 iterations, elite 0.1. It rolls out s_{t+1} = s_t + φ([s_t, a_t])ᵀW with the given task reward and executes the first action (MPC).

**What is "FTL-optimal", and under which assumptions.**
- **Exact (dense case).** With s = all coordinates, the update is the closed-form ridge solution on all past data. This is the "joint training" solution, so the dense learner cannot forget in the sense of deviating from joint training on the stored statistics. [THM-src] Eq. 3-4; [HYP] LIT-C: this is the same equivalence the directive's architecture A requires.
- **Sparse case (Lemma 1).** Each update exactly minimises the full cumulative objective over the active block, with the inactive block fixed. It is block-coordinate (Gauss-Seidel) descent on a strictly convex quadratic.
  - The ridge term makes the block minimiser unique. This is the stated change from Losse's Algorithm 2, which had no regulariser.
  - **[HYP] LIT-C:** W tracks, but can lag, the exact joint solution when consecutive active sets overlap and data arrive. The size of the lag is not reported. This is Q-LITC-1.
- **Theorem 1** [THM-src] App. E. Regret ≤ (1/λ)c²_W + 5λ(K²r²_M+1)c²_y·D(log T + 1). With λ tuned this gives O(c_W c_y √((K²r²_M+1) D log T)), under three assumptions:
  - A1: for all x, ‖φ(x)φ(x)ᵀ − (1/t)Σφφᵀ‖₂ ≤ 1/(λt).
  - A2: ‖y_t‖ ≤ c_y with y_{t,i} ≥ 0, and ‖W‖_F ≤ c_W.
  - A3: a lower bound on K that can equal D.
- **[HYP] LIT-C critique** (D-LITC-1):
  - A1 says every new input looks like the running average. This is false on the first visit to a new task region, which is the event that defines CRL.
  - A2 forbids negative state differences.
  - A3 may force dense updates.
  - Lemma 2 applies Loewner-type inequalities to non-square W.
  - The regret is for one-step regression, not return.
  - The paper calls these assumptions "mild". We do not.
  - The non-forgetting evidence is therefore (a) exact sufficient statistics plus (b) feature locality, and the empirical results.

**Results** [EMP-src] Table 1. Continual Bench, 6 tasks × 100 episodes, 7 seeds; AP = final average success, Reg = regret:

| agent | AP (%) | Reg (%) |
|---|---|---|
| OA | 72.93 | 27.62 |
| Perfect-Memory deep MLP world model (retrained to early stopping every 250 steps) | 73.09 | 30.95 |
| Coreset (10K reservoir) | 61.83 | 30.83 |
| SI | 39.96 | 33.57 |
| Fine-tuning | 24.86 | 37.74 |
| SAC + PackNet | 41.72 | 78.50 |
| SAC + EWC | 31.45 | 77.38 |
| SAC + Perfect Memory | 41.51 | 77.58 |

Other results:
- Old-task model MSE stays flat for OA and rises for the deep baselines (App. C).
- "Model utilisation" (fraction of activated weights) grows with tasks.
- Sparser grids (larger Λ) mean more capacity at the same update cost. Λ = 5 under-fits.
- Compute: 10–15 h per run on 1 A100 + 16 CPUs.

**Limitations** — the authors' plus LIT-C's:
- State-based observations only. No uncertainty and no explicit exploration.
- Episodic with explicit task switches.
- Fixed object positions in the released environment.
- Only 6 tasks, with no recurrence, contradictory dynamics or mechanism change.
- Planner is given the reward function and the per-task goal data (C-LITC-15).
- Memory is O(D²): about 4.7 GB in float64 if A is dense (C-LITC-4).

---------------------------------------------------------------------------------------------------------------

## 4. What ContinualBench is and what it requires

[CODE sail-sg/ContinualBench@a4fdb3b, MIT]

**What it benchmarks.**
- One Sawyer arm (Meta-World primitives) on a table with 6 objects placed far apart: button, door, window, faucet, peg, block.
- Tasks: button-press, door-open, window-close, faucet-close, peg-unplug, pick-place.
- All tasks share one dynamics: the "unified world" premise.
- Paper task order: pick-place, button-press, door-open, peg-unplug, window-close, faucet-close.

**Interface.**
- Observation, 26 dimensions: hand xyz, gripper openness, 7 object poses, gripper direction, 2 pad offsets.
- Action, 4 dimensions: mocap xyz delta × 1/100, plus gripper torque.
- `max_path_length` = 500.
- `step()` returns the old gym 4-tuple `(obs, reward_dict[all 6 tasks], done, info_dict[all tasks])`. The env has no early termination on success.
- Success thresholds are per task (e.g. door ≤ 0.08, button ≤ 0.024).
- Torch reward functions for planning need `env.get_init_state()` (per-task targets and initial TCP).
- `set_task()` changes only the hand start position, which is fixed per task, and the camera. Object positions are constants, so there is no randomisation.

**Metrics** (from the paper, not computed in the repo):
- AP(w) = mean success over tasks seen so far.
- Reg(w) = normalised area between the success curve and the oracle 1.0.
- App. C adds per-task world-model MSE.

**Dependencies.**
- `pyproject` declares only `glfw==2.5.0`.
- The code also needs:
  - `mujoco` (official bindings);
  - `gym` with the old API (not gymnasium);
  - `numpy`, `torch`, `dm-tree`.
- `tests/control_env.py` also needs `mbrl-lib`, `omegaconf`, `tyro`, `PIL` and `tqdm`.
- None of `mujoco`, `gym`, `dm-tree` or `mbrl` is in `/workspace/venvs/clr`. Running it needs a separate scratch venv (coordinator decision; see final report).

**CPU feasibility.**
- MuJoCo stepping is cheap.
- The costs are the planner (150 × 15 × 3 = 6,750 model steps per real step) and the sparse update.
- The paper budget is 600 episodes × up to 500 steps. The estimate for that run and the plan for a reduced one are in §6.1.

**What it does not contain:** the OA agent, the deep-model baselines, an evaluation harness, or seeds/configs for Table 1.

---------------------------------------------------------------------------------------------------------------

## 5. Repository findings (details in `kb/repos_C.jsonl`)

| repo @ sha | license | core update (as implemented) | CPU | caveats |
|---|---|---|---|---|
| shibhansh/loss-of-plasticity @3138c55 | MIT | `lop/algos/gnt.py`: running utility (η = 0.99, bias-corrected) per unit, replace ρ·eligible lowest-utility mature units, U(±gain√(3/fan_in)) incoming, zero outgoing, mean contribution → next bias, reset Adam state | slowly-changing regression ≈ 15 CPU-min/run (generator writes ≈ 0.8 GB, so regenerate on the fly); permuted MNIST feasible only scaled down; ImageNet/CIFAR/RL not on CPU | maturity-key bug (10 vs 100); "stable rank" = srank_0.01; `rl/run.sh` pins to cores 0-100, so never run it as is here |
| google-research/l2p @dd8836e | Apache-2.0 | cosine top-k key-query prompt selection on frozen-ViT [cls], loss CE − coeff·Σ sim | needs JAX + 413 MB ViT-B/16 checkpoint (over the 300 MB disk rule) | train-time logit masking; batch-majority prompt voting at test; config differs from paper (CIFAR pool 10, length 10, top-k 4, coeff 1.0 vs paper M = 10, N = 5, Lp = 5, λ = 0.5) |
| arunmallya/packnet @7b6032c | none found | per-layer magnitude pruning of current-task weights (0.5 then 0.75, 0.75, none); integer owner mask; test applies mask ≤ task idx | CUDA hard-coded | biases and BN frozen ("nobias-nobn"); task id required |
| oleksost/LMC @7b84bb6 | none at root | per-module AE reconstruction score; batch-level z-score; add module when all modules in a layer are outliers and frozen; soft routing softmax(−log L_str) × batch prior | torch 1.7 era, CTrL data | README long-stream numbers use task id at test |
| awarelab/continual_world @73f63bb | none found | TF2 SAC (4×256 LN MLP), CL regularisers and PackNet; multi-head by one-hot task id | MuJoCo 2.0 + mujoco-py; ≈ 17-55 h/CW20 run estimated (not measured) | perfect-memory config holds 2e7 transitions |
| sail-sg/ContinualBench @a4fdb3b | MIT | environment only (§4) | env cheap; agent cost in §6 | no agent code; undeclared deps |

**Helper verification.** The loss-of-plasticity, L2P, PackNet, LMC and Continual World rows were inspected by a LIT-C helper at code level. LIT-C spot-checked the loss-of-plasticity items against `raw.githubusercontent.com` at the pinned SHA.

---------------------------------------------------------------------------------------------------------------

## 6. CPU-scale reproduction plan [PLANNED]

**Compute envelope** (README rule 2):
- `taskset -c 48-55,96-103`, 4 threads per process.
- No GPU.
- Downloads ≤ 300 MB.
- All code to be written under `src/clr/`, by implementation teams, not LIT-C. Manifests go in `experiments/` before running.

### 6.1 (i) Online world model + planning: OA, in three stages

**Stage A — analytic core, no simulator. Minutes of CPU.**

1. Implement the Losse encoder:
   - P ~ N(0, I/(S+A));
   - sigmoid;
   - per-grid ρ = 2 soft binning with Λ bins/axis (4 active corners per grid);
   - D = κΛ².
2. Implement three solvers on the same stream:
   - **(a) exact.** A, B accumulated; W = (A + I/λ)⁻¹B by Cholesky, re-solved every step.
   - **(b) OA sparse rule.** Exactly Fig. 7, line 7. Compute A_{s,s̄}W_{s̄} as A_{s,:}W − A_{ss}W_s.
   - **(c) batch ridge** on all raw data, as the reference.
3. Tests. Pass/fail tolerances must be registered before running:
   - **T1.** (a) equals (c) to relative error ≤ 1e-9 in float64 at every checkpoint (FTL ⇔ joint training).
   - **T2.** Report ‖W_b − W_a‖_F / ‖W_a‖_F and the prediction gap on held-out points from every past region, over time. This answers Q-LITC-1.
   - **T3.** As T2, with extra block sweeps per step (1, 2, 4) and with a periodic dense re-solve.
4. Data: the Losse piecewise-random-walk stream (y = sin(2πx²) with drifting input mean; correlation levels d ∈ {0, 0.41, 0.62, 0.9}). Compare against an MLP trained online and with reservoir replay.
5. Sizes: κ = 40–100, Λ = 9, giving D = 3,240–8,100 and dense A of 84–525 MB in float64.
6. Persistence check (directive §16): save (A, B, W), reload in a fresh process, and require bit-identical predictions on a fixed probe set.
   - Persist W, not only (A, B). C-RETG-11 shows re-solving from statistics changes bits across thread counts.

**Stage B — controlled unified-dynamics MDP in pure numpy. Tens of minutes per seed.**
- Environment:
  - a 2-D point-mass or "arm" on a plane;
  - k objects at fixed, spatially separated locations (an analogue of Continual Bench);
  - tasks = reach / push object i to its goal, with reward given as in OA.
- Two variants:
  - **B1, unified dynamics.** OA's premise.
  - **B2, mechanism change.** At task 4 the friction or "wind" mechanism in one region changes. This makes same (s, a) → different s', and directly tests Q-LITC-2: does FTL average the two dynamics? It is also a first growth-vs-mechanism probe.
- Planner: numpy iCEM with N = 150, H = 15, 3 iterations, elite 0.1, colored noise β = 2, shift-init, elite memory.
- Baselines, all with the same planner:
  - deep MLP world model (4×200, Adam 4e-4, batch 256) with fine-tuning, reservoir coreset (10K), SI, and perfect memory retrained every 250 steps to early stopping (5 % holdout, patience 5), as in App. A.5;
  - FTL-exact (solver a);
  - oracle-simulator MPC, as the upper bound and the attribution control for Q-LITC-6.
- Metrics:
  - AP(w), Reg(w);
  - per-task model MSE matrix R[t, i];
  - routing: none needed;
  - W-lag (T2);
  - memory (bytes of A, B, W);
  - wall-clock per real step;
  - plasticity: adaptation episodes to first success on each new task, compared with a fresh OA.
  - At least 5 seeds with CIs.
- **Cost estimate** [HYP]: κ = 100 (D = 8,100, K = 400). Per real step:
  - update ≈ 400×8,100×S multiply-adds plus a 400³ solve;
  - planning ≈ 150×15×3 gathers of 400×S.
  - Total ≈ 10–30 ms on 4 threads, i.e. 30k–100k real steps in about 0.5 h.

**Stage C — Continual Bench itself.** Requires a separate scratch venv with `mujoco`, `gym` (old API, e.g. 0.26 compatibility), `dm-tree` and `torch`, total < 300 MB. Needs coordinator approval.
1. Smoke test: random actions, reward/success dicts, `get_init_state()`.
2. Oracle MPC via `tests/control_env.py` or our numpy iCEM with simulator rollouts, on 2 tasks.
3. OA with κ = 100 on the paper task order. Start with 3 tasks × 50 episodes, then the full 6 × 100 if per-step cost ≤ 50 ms.
   - Paper scale is κ = 300 (D = 24,300, dense A ≈ 4.7 GB f64): **[HYP]** ≈ 0.2 s per real step, so 300k real steps ≈ 17 h. That is not affordable in our lane without reducing κ or using float32.
4. Report against the paper's Table 1 only as "reduced-scale reproduction", never as a replication of their numbers.

**Falsification targets for (i):**
- **OA claim** "no forgetting while learning new tasks". Fails if any old-task success drops by more than 2 pp (directive threshold) after later tasks in B1.
- **Claim** "matches perfect memory with constant overhead". Compare AP and per-step cost.
- **LIT-C hypothesis** that FTL averages conflicting mechanisms. B2: old-region error after the change vs a mechanism-indexed model.

### 6.2 (ii) Loss-of-plasticity benchmark (CPU)

1. **Slowly-changing regression** (Dohare's "bit-flipping").
   - 20 inputs: 15 slowly changing bits plus 5 random bits.
   - Target network with 100 LTU features.
   - Learner: 1 hidden layer of 5 units.
   - Flip one slow bit every 10,000 steps, as in the paper (the repo's default resamples all 15; use `flip_one_prob`).
   - 1M steps.
   - ≈ 15 CPU-min per run.
   - Generate data on the fly instead of writing 0.8 GB.
2. **Online Permuted MNIST, scaled.**
   - 3 hidden layers of 100 units (a size Dohare also tested).
   - Batch size 1, single pass.
   - 10,000 examples per task (sampled with replacement) instead of 60,000.
   - 300 tasks: 3M SGD steps.
   - **[HYP]** ≈ 10–20 min per run in numpy or torch at 4 threads.
   - MNIST download ≈ 11 MB.
   - Report online accuracy per task.
3. **Random-label MNIST** (Kumar 2024 style), as a target-shift control.
4. **Revisit protocol** (Abbas style): cycle through 5 permutations 20 times. Report performance on the k-th revisit vs a fresh network. This separates plasticity from forgetting.

**Learners**, under identical budgets and seeds (≥ 5) with step-size sweeps registered:
- SGD/backprop;
- L2;
- Shrink-and-Perturb;
- L2 Init;
- LayerNorm + weight decay (Lyle 2024);
- ReDo (τ = 0, 0.025);
- CBP (ρ ∈ {1e-5, 1e-4}, η = 0.99, maturity 100 — the stated value, not the buggy 10);
- CReLU at matched parameter count;
- a "frozen network" control, which must fail the plasticity test (directive §10).

**Metrics** (all from §2.6):
- dead %;
- τ-dormant %;
- effective rank and srank_0.01 (both, labelled correctly);
- mean |w|;
- gradient ℓ0/ℓ2;
- online accuracy per task;
- learning-curve AUC per task;
- adaptation speed (steps to 90 % of a fresh network's accuracy);
- for the revisit protocol, a forgetting matrix.

**Acceptance check for later CAM modules.** "Sustained adaptation ≥ 95 % of a matched freshly initialised learner" (directive §17) is measured directly as the ratio of per-task AUC to a fresh network on the same task.

**Use as CAM baseline.** The same harness then runs CAM's trainable modules, with protected modules excluded from recycling. Report adaptation-speed ratio and retention together, so a method cannot pass by freezing everything or by recycling everything.

---------------------------------------------------------------------------------------------------------------

## 7. The 10 most decision-relevant findings for CAM

1. **Exact retention in this literature always comes from one of two sources.**
   - (a) Frozen parameters plus an oracle-selected pathway: PNN, PackNet, HAT, SupSup GG, CSP, MNTDP, Continual World PackNet. [PR]/[CODE]
   - (b) Exact sufficient statistics of a convex objective: OA/Losse, where the dense solve equals joint ridge on all past data. [THM-src]
   - No task-agnostic neural method reviewed has an exact retention guarantee. CAM's retention story must name which of (a) or (b) it uses, and where the router or feature map sits.
2. **The router is where retention fails.**
   - Theory: task-id inference = OOD detection [THM-src] Kim 2022.
   - Theory: a continually trained gate does not converge [THM-src] Li 2025.
   - Practice: LMC is below oracle routing on 30/100-task streams [EMP-src].
   - Several "task-agnostic" numbers rely on task-pure test batches [CODE L2P, LMC].
   - CAM routing must be evaluated per sample, with routing accuracy reported (D-LITC-2/3).
3. **Growth that tracks mechanisms rather than tasks is shown only when the mechanism structure is given.** Examples: a known compositional graph (Mendez 2022), or a finite set of recurring ground-truth models (Li 2025).
   - Learned triggers (LMC z-score, CoPE probes, DEN loss, CN-DPM novelty) are input-novelty tests. They give constant-factor or sub-linear savings, not mechanism counts.
   - **[HYP] LIT-C:** a per-factor change test (CDL parents, adaptation speed, shift counting) is the untested missing piece.
4. **OA is the right Phase-2 baseline, but its guarantee is narrower than its abstract.**
   - FTL-optimality is exact only for the dense solve.
   - The sparse step is block-coordinate.
   - The regret bound needs assumptions that rule out first visits to new regions, and it concerns one-step regression.
   - Reproduce it with the dense-vs-sparse lag measurement first (§6.1 Stage A; D-LITC-1). [THM-src] + [HYP]
5. **OA's empirical result is strong but narrow.** 72.93 % AP, matching a perfect-memory deep model at constant per-step cost [EMP-src], over:
   - 6 tasks with fixed objects;
   - shared dynamics;
   - a reward oracle for the planner.
   - No released agent code.
   - O(D²) memory: about 4.7 GB at the paper's D.
   - It does not test conflicting or changing mechanisms (Q-LITC-2).
6. **Separate task-independent dynamics from task-specific reward or objectives.** OA, SF/GPI and the Kessler interference result agree. Retention and transfer are easiest when the shared, reward-independent mechanism is learned once and objectives are supplied or kept small: OA reward functions, SF reward vectors w, CSP α. This directly supports the directive's architecture G.
7. **Replay-based CRL retains episodically, not parametrically.**
   - CLEAR, Continual-Dreamer and resets-plus-buffer (primacy bias) keep knowledge in the buffer.
   - Under directive §16 they must be evaluated with the buffer removed after reload, or counted as memory-enabled systems.
8. **Plasticity loss is real, has several independent causes, and no single metric captures it.**
   - Evidence: Dohare (Nature), Abbas, Lyle 2023/2024, Kumar 2021.
   - Cheapest robust default for trainable modules: LayerNorm + weight decay (Lyle 2024) [EMP-src].
   - Strongest explicit remedy: CBP.
   - Track at least dead/dormant %, effective rank/srank, |w|, gradient norms and adaptation-speed ratio.
9. **Every effective plasticity remedy moves parameters toward a fresh state.** CBP, ReDo, S&P, L2 Init, resets and soft reset all do. They are incompatible with protected pathways unless restricted to declared renewable capacity.
   - Function-preserving variants exist: ReDo with τ = 0, plasticity injection, CBP's zeroed outgoing weights plus bias compensation.
   - Their exactness holds only at the moment of recycling or insertion. **[HYP] LIT-C**
10. **Benchmarks: no standard CRL benchmark tests what CAM needs.** Missing are task-agnostic evaluation, recurrence, mechanism change, growth accounting and CPU-scale compute.
    - Continual World gives task ids and has conflicting dynamics.
    - ContinualBench has 6 fixed tasks, the environment only, and undeclared deps.
    - CORA and CompoSuite are heavy.
    - CAM therefore needs its own Stage 5–6 controlled environments, which §6.1 Stage B seeds, before Stage 7. ContinualBench can serve Stage 7 after a venv decision.

## 8. Open questions (also in `kb/open_questions.md`)

- **Q-LITC-1.** How large is the lag between the sparse and exact FTL solutions, and what fixes it?
- **Q-LITC-2.** What happens to OA under conflicting or changed dynamics?
- **Q-LITC-3.** How does OA scale in state dimension under O(D²) statistics?
- **Q-LITC-4.** Can expansion triggers be made per mechanism?
- **Q-LITC-5.** Can a router protocol be both convergent and open-ended?
- **Q-LITC-6.** How much of OA's success is the model and how much the planner's privileged reward/goal access?
- **Q-LITC-7.** Which plasticity metric predicts loss of adaptation speed in CAM modules?

## 9. Not done / not verifiable here

- Nothing was trained or reproduced. All repository records are code reads or syntax/import checks only.
- The OA agent, Losse code and CoPE code were not available or not verified.
- Nature full text was not fetched.
- OpenReview was blocked.
- 57 of the 100 records were checked at abstract/metadata level only (24 more had PDF text with key passages checked). They are marked in `read_depth` and should not be cited for details beyond what that field states.
