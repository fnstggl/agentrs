# Citation graph of the Ideal Continual Learner (ICL)

Peng, Giampouras & Vidal, *The Ideal Continual Learner: An Agent That Never Forgets*, ICML 2023 (PMLR v202), arXiv 2305.00316. Literature team E (LIT-E), 2026-12-08. Evidence tags follow the lab README. All papers listed were fetched. Venues for arXiv items come from Semantic Scholar or OpenAlex metadata unless noted otherwise.

## 1. How the citer set was built (completeness)

- **Semantic Scholar.** `/graph/v1/paper/396de2462809a70085d7a82f93db59808ad1c380/citations`, paged with limit 100 and including citation contexts. It returned 50 citing records (paper citationCount = 50 on 2026-12-08).
- **OpenAlex.** `works?filter=cites:W4367694231` returned 47 records. Nine of these are not matched by title in Semantic Scholar, so the union is 59 rows.
- **Duplicates.** Five pairs are the same work under two records: S2-10/19, S2-12/30, S2-27/45, S2-28/48 and S2-36/49. OA-9 is a thesis that contains S2-28. This leaves about 54 distinct works.
- **Extra searches.** These found no additional citers:
  - arXiv API phrase searches (`abs:` and `all:"ideal continual learner"`);
  - Semantic Scholar keyword search;
  - several web searches;
  - the first author's other 2023–2026 papers;
  - full-text checks of 8 candidate papers.
- **Not searched.** Google Scholar "cited by" was not queried, because it cannot be reached without a browser session. A few citers known only to Google Scholar may therefore be missing.
- **Caveats.**
  - *Memory-Statistics Tradeoff* (ICLR 2026) cites ICL only in its ICLR version. Its arXiv v1 does not.
  - The journal version of the out-of-distribution time-series survey (OA) was not checked, and its arXiv v3 has no ICL reference.
- **How rows were classified.** A row was classified from its Semantic Scholar citation context only when that context clearly shows a passing citation. Every paper that engages ICL substantively was read in full text: 21 papers, listed in Section 4.

**Class counts (59 rows).**

| class | rows | distinct works |
|---|---|---|
| extends-theory | 3 | 2 |
| addresses-limitation | 10 | 8 (one inferred from an abstract) |
| applies | 3 | 3 |
| merely-cites | 43 | – |

About 80% of the citations are passing references, typically in lists of continual linear-regression theory. The substantive engagement comes from a small cluster: the authors' own follow-ups (Peng & Vidal; Peng et al. 2026; LoRanPAC), the Penn primal–dual group (Elenter, Ribeiro), PMF-CL (Nair et al.) and the continual-linear-regression theory community (Evron, Levinstein, Schliserman, Li & Hiratani).

## 2. ICL's limitations (from the paper itself) and what the citers did about them

The limitation labels below come from the ICL text (`ar5iv 2305.00316`): Assumption 1/2, Example 1, Prop. 5 and footnote 3, Remark 4, Remark 6, Conclusion, and the Appendix remark on task-agnostic use.

| # | ICL limitation | addressed by | how far | status for CAM |
|---|---|---|---|---|
| L1 | Shared global minimizer (Assump. 1/2); conflicting tasks make ICL "obsessed with the past" (Example 1) | **PMF-CL** (Nair, Eryilmaz, Liu 2026; Thms 4.2, 4.3, 5.2, 5.3). Partly: **Primal-Dual CL** (Elenter et al.; δ-Hausdorff similarity, Prop. 1), **MDS** (Li et al.; "do-not-regress" constraints), **Math of CL** (Peng & Vidal; RLS weighted average, Kalman filter with per-task θ_i), **Zhu et al. 2025** (martingale drift, linear), **Peng et al. 2026** (known invertible task maps) | Exact only for quadratic losses: PMF-CL computes the joint/Pareto ERM solution incrementally, with an exact forgetting formula. Bounds only for QUB losses (logistic via Böhning). PMF-CL states that "zero-forgetting in general is impossible" for conflicting tasks [PP][THM-src] | **Open**: nobody gives a retention guarantee for conflicting tasks beyond quadratic surrogates. For CAM, a conflict has to be handled outside ICL: arbitration or Pareto weighting with an explicit forgetting value, or a context key that separates the tasks so they stop conflicting [HYP] |
| L2 | i.i.d. samples within tasks | **Peng et al. 2026** (structured autoregressive task dependency, x_t = g_t(x_1..t−1)); **Zhu et al. 2025** (non-i.i.d. data, martingale-difference noise, almost-sure convergence, generalized linear models) | Linear and generalized-linear models only | Partly addressed |
| L3 | No exact or tractable implementation for deep nonconvex networks | **LoRanPAC** (frozen ViT + random ReLU features + min-norm head on a continually truncated SVD); **Math of CL Thm 6** (layer-wise gradient projection keeps every layer's features on past samples exactly invariant); **Primal-Dual CL**, **MDS** (constraint/penalty methods on deep nets, no exactness) | Exact invariance exists for layer-wise projection, but "we often have P^{ℓ−1}_{t−1}=0 … no parameters will be updated" (Math of CL, Sec. on GP): exactness eventually gives zero plasticity | **Open**: no exact ICL with persistent plasticity for trainable deep networks. The only exact deep construction (layer-wise null space) saturates once each layer's input space is spanned [THM-src] |
| L4 | log T in the generalization bound (union bound); task-agnostic use makes T huge | **Peng et al. 2026**, Thms 1 and 3: excess risk Õ(1/Σn_t), i.e. Õ(1/T) under their task-dependency model | Under that model only; ln T stays in the per-task sample requirement | Partly addressed |
| L5 | Storage of K_t (a null-space basis is up to n×n, quadratic) | **PMF-CL**: O(d²), independent of T. **LoRanPAC**: O(E k_t + k_t²) via truncation (error-bounded, not exact). **Memory-Statistics** (Li, Wu, Braverman, ICLR 2026): O(kd) top-k Hessian eigendirections, risk ≤ joint risk·(1+n/k^α), for 2 linear tasks only. Negative results: isotropic O(d) regularization reaches only O(1/k) loss (Levinstein et al., NeurIPS 2025); replaying few samples can provably increase forgetting (Mahdaviyeh et al. 2025) | No method keeps exact zero forgetting with sub-quadratic memory for many tasks | **Open**, and decisive for CAM: exactness costs Θ(d²) state per protected linear layer unless the protected subspace is low-rank (store only the basis, O(d·r)) [HYP] |
| L6 | Noiseless formulation (ICL†) | PMF-CL, LoRanPAC (noisy model Y = W*H + E, train/test MSE bounds Thms 1–2), Peng et al. 2026, Zhu et al. 2025, Memory-Statistics, Kalman-filter part of Math of CL | Linear models | Addressed for linear models |
| L7 | Exactness only up to numerical SVD | **LoRanPAC**: continual truncation with error bounds tied to the truncation ratio γ_t; numerically stable for hundreds of tasks | Bounded, not exact | Addressed (approximate) |
| L8 | Rank-driven expansion for deep nets ("New Knowledge = New Parameters"; "important extension as future work") | Nothing at theorem level. Tangential: D-RLS class-driven output neurons (Math of CL), per-task low-rank heads (MDS), residual-driven random-projection growth at initialization (Guided RP, S2-9) | – | **Open**: our Part 4 Q4 direction is unclaimed in the literature |
| L9 | No positive backward transfer (Remark 6) | **Math of CL Thm 7**: a Kalman filter + RTS smoother under a linear-Gaussian task-drift model gives Σ_{i\|t} ⪯ Σ_{i\|s}, i.e. provable improvement of past-task estimates | Linear-Gaussian only | Partly addressed |
| L10 | Task boundaries or identity during training | LoRanPAC and the online world-model RL paper need no task identity; Kim & Saad claim it without a specific guarantee | Empirical / linear | Partly addressed |

## 3. Synthesis

1. **ICL has been extended mostly sideways, not upward.** All exact results among the citers, extended or new, are for linear or quadratic models or a linear head on frozen features [THM-src]:
   - Evron et al. Prop. 5.5 (full Fisher weighting = ICL for realizable regression);
   - Math of CL Thms 4–6 (ICL = min-norm = RLS with β→0 = APA†; ORFit = ICL);
   - PMF-CL Thm 4.3;
   - Memory-Statistics Cor. 6.

   The equivalences (ICL ≡ min-norm least squares ≡ OGD under Assumption 1 ≡ RLS limit ≡ full-Fisher regularization) are now well established. ICL is "just" exact recursive least squares with a hard null-space constraint [THM-src, Peng & Vidal 2025].
2. **The deep-network gap is unchanged since 2023.**
   - The only exact deep construction is layer-wise gradient projection: Math of CL Thm 6, inherited from GPM-type methods.
   - It guarantees that each layer's features on past inputs are preserved exactly.
   - It loses all plasticity once the span of past inputs fills a layer's input space.

   This is the precise form of the "exactness vs plasticity" trade-off that CAM's Part 4 must break. A layer can only keep learning new directions if its input dimension exceeds the rank of everything it must protect. That is an argument for very wide (high-dimensional, random or sparse) feature layers in front of an exactly-updated readout [HYP].
3. **Conflicting tasks are where ICL ends.**
   - PMF-CL shows that the natural replacement for "never forget" under conflict is Pareto-minimal forgetting, computed exactly for quadratic losses with O(d²) memory independent of T.
   - Primal-Dual CL and MDS replace "stay optimal" with tolerance or "do not regress" constraints.

   For CAM the clean design is: (a) protected computations live in a subspace or slot set where ICL's assumption holds by construction, for example disjoint keys or contexts; (b) genuinely conflicting updates are routed to new context-keyed capacity instead of overwriting [HYP].
4. **Storage remains quadratic whenever retention is exact.**
   - Every exact method keeps a d×d object: a null-space projector, Fisher/Hessian or information matrix.
   - Sub-quadratic variants (O(kd) eigen-directions, O(d) isotropic regularization, small replay) all lose exactness or add forgetting.
   - Small replay can provably increase forgetting (Mahdaviyeh et al.).

   The literature contains no sub-quadratic exact representation of K_t for general task streams. Low rank of the protected subspace (store a basis, O(d·r)) is the only exactness-preserving compression. This is exactly ICL's matrix-factorization case [THM-src: ICL Sec. 3.2; HYP for CAM].
5. **Rank-driven expansion (ICL Remark 4) is unclaimed.** No citer turns "new knowledge = new parameters = rank of the novel residual" into a deep or nonlinear architecture with guarantees. This is an open niche for CAM's Part 4 Q4 [EMP-src: absence across 54 works; HYP].
6. **Generalization side.** Peng et al. 2026 removes the log T dependence and handles dependent tasks with Õ(1/T) excess risk under structured dependency. Zhu et al. 2025 handles non-i.i.d. streams almost surely for generalized linear models. Neither touches nonlinear representation learning.

## 4. Full classification table (59 rows)

The basis column says what was read for the classification: "context" means the Semantic Scholar citation snippets, "abstract" means the abstract or metadata only, and "fulltext" means the passages citing ICL were read. The classes are:

- **extends-theory**: proves new results about ICL itself or generalizes the framework.
- **addresses-limitation(Lx)**: explicitly targets one of L1–L10.
- **applies**: uses ICL's formulation or assumption as a building block.
- **merely-cites**: the citation is in passing.

| # | title | first author et al. | year | venue | arXiv/DOI | class | limitation(s) addressed | basis | one-line note |
|---|---|---|---|---|---|---|---|---|---|
| S2-0 | Federated Soft Poly-Level Learning Over a Distributed Network with Guaranteed Convergence | Jiao et al. | 2026 | IEEE Trans. Networking | 2611.17722 / 10.1109/ton.2026.3756120 | applies | – | fulltext (Sec. V-A) | Uses ICL's bilevel formulation of CL ("can be expressed as a bilevel optimization problem [76]") as a test task for its federated poly-level solver. |
| S2-1 | Near-Optimal Last-Iterate Convergence of SGD in the Smooth Interpolation Regime | Schliserman et al. | 2026 | arXiv | 2610.25469 | merely-cites | – | context | Appears in a list of continual linear regression and classification theory. |
| S2-2 | Formalizing Forgetting: Theory of Forgetting for Online Continual Learning | Cao et al. | 2026 | arXiv | 2610.14787 | merely-cites | – | fulltext | Related work only: "specific mechanisms, such as ... the Ideal Continual Learner (Peng et al., 2023)". |
| S2-3 | Theory of Continual Learning Against Data Poisoning Attacks | Hu et al. | 2026 | arXiv | 2606.29841 | merely-cites | – | fulltext | Intro: regularization-based CL "to provide rigorous generalization bounds (Peng et al., 2023; 2025)". |
| S2-4 | Convergence of Continual Learning in Homogeneous Deep Networks | Schliserman et al. | 2026 | COLT | 2606.30559 | merely-cites | – | fulltext | Cited in a list of "algorithmic effects" (Intro). |
| S2-5 | Towards self-adaptive learning: survey on CL under harsh conditions | Razavi-Far et al. | 2026 | Neurocomputing | 10.1016/j.neucom.2026.134136 | merely-cites | – | abstract | Survey. No citation context available; could not open the full text. |
| S2-6 | PMF-CL: Pareto-Minimal-Forgetting Continual Learner for Conflicting Tasks | Nair et al. | 2026 | arXiv | 2605.19145 | addresses-limitation | L1 (full, for quadratic/QUB losses), L5 (T-independent O(d^2)), L6 | fulltext | Drops the common-minimizer assumption and returns the hindsight Pareto/joint-ERM solution, which gives exact Pareto-optimal forgetting (Thm 4.3) and a bound for QUB losses (Thm 5.3). |
| S2-7 | Implicit Target Shift in Online Learning | Li et al. | 2026 | – | 2605.07886 | merely-cites | – | context | Cites ICL for joint training as the offline ideal. |
| S2-8 | Recovery Guarantees for CL of Dependent Tasks | Peng et al. | 2026 | arXiv | 2604.17578 | addresses-limitation | L2, L4, L6; L1 partial | fulltext | Models autoregressive task dependency and gets error bounds that decrease with T, versus ICL's log T (Remark 4, Thms 1–3). |
| S2-9 | Enhancing PTM-based Continual Representation Learning via Guided Random Projection | Li et al. | 2026 | ECCV (per S2) | 2603.19145 | merely-cites | (L7 tangential) | fulltext | Cites ICL only as motivation ("scaling up the RPL dimension expands the available null space"). Builds a well-conditioned random projection layer. |
| S2-10 | CL Through the Lens of Adaptive Filtering: A mathematical tutorial | Peng et al. | 2026 | IEEE Signal Processing Magazine | 10.1109/MSP.2026.3657516 | extends-theory | L1, L9; L3/L8 partial | fulltext (arXiv version 2504.17963; I did not read the journal text) | Journal version of S2-19; Semantic Scholar's open-access link points to arXiv 2504.17963. |
| S2-11 | Understanding the Role of Rehearsal Scale in CL | He et al. | 2026 | arXiv | 2602.20791 | merely-cites | – | context | One sentence summarizing ICL. |
| S2-12 | Continual Diffuser (CoD) | Hu et al. | 2025 | IEEE TNNLS | 10.1109/TNNLS.2025.3598928 | merely-cites | – | context | Cited as an example of rehearsal (same work as S2-30). |
| S2-13 | Fast Last-Iterate Convergence of SGD in the Smooth Interpolation Regime | Attia et al. | 2025 | NeurIPS | 2507.11274 | merely-cites | – | context | Appears in a list of continual linear regression papers. |
| S2-14 | Continual RL by Planning with Online World Models | Liu et al. | 2025 | ICML | 2507.09177 | applies | – | fulltext | Designs Continual Bench so ICL's multitask-solution assumption holds. Notes that ICL-style subspace methods "may exhaust the solution space". Its world model stores sufficient statistics and does not forget. |
| S2-15 | Optimal Rates in Continual Linear Regression via Increasing Regularization | Levinstein et al. | 2025 | NeurIPS | 2506.06501 | merely-cites | (L5 discussed) | fulltext | Discussion section: a full Fisher matrix gives zero seen-task loss at O(d^2) memory, citing ICL Prop. 5. Its own isotropic O(d) scheme reaches O(1/k) loss but not zero forgetting. |
| S2-16 | Replay Can Provably Increase Forgetting | Mahdaviyeh et al. | 2025 | arXiv | 2506.04377 | merely-cites | (L5 discussed) | fulltext | Says the ICL instantiation "could require up to order d^2 bits". Proves that replaying fewer than d samples can increase forgetting (Thm 3.2). |
| S2-17 | One Rank at a Time: Cascading Error Dynamics in Sequential Learning | Vandchali et al. | 2025 | arXiv | 2505.22602 | merely-cites | – | fulltext | ICL is ref. [47], cited only in "subspace tracking ... [44, 45, 46, 47]". |
| S2-18 | Measuring Representational Shifts in CL | Kim et al. | 2025 | ICML | 2505.20970 | merely-cites | – | context | Related work only. |
| S2-19 | Mathematics of Continual Learning | Peng et al. | 2025 | arXiv | 2504.17963 | extends-theory | L1, L9; L3/L8 partial | fulltext | Proves the ICL update equals Min-Norm, APA-dagger, ORFit and RLS(beta→0) (Thm 5, Lemma 1). Covers GP non-forgetting for deep nets (Thm 6) and positive backward transfer via the Kalman/RTS smoother (Thm 7). |
| S2-20 | From CL to SGD and Back: Better Rates for Continual Linear Models | Evron et al. | 2025 | – | 2504.04579 | merely-cites | – | fulltext | Cited in a list of "algorithmic effects" (footnote 1). |
| S2-21 | Global Convergence of CL on Non-IID Data | Zhu et al. | 2025 | arXiv | 2503.18511 | addresses-limitation | L2, L6; L1 partial (linear) | fulltext | Proves almost-sure convergence and forgetting/regret rates without i.i.d. data or persistent excitation, using RLS-type updates. |
| S2-22 | Parabolic Continual Learning | Yang et al. | 2025 | AISTATS | 2503.02117 | merely-cites | – | context | One sentence on memory. |
| S2-23 | Skill Expansion and Composition in Parameter Space (PSEC) | Liu et al. | 2025 | ICLR | 2502.05932 | merely-cites | – | fulltext | Lists ICL as a "rehearsal-based" method. |
| S2-24 | Optimal Task Order for CL of Multiple Tasks | Li et al. | 2025 | ICML | 2502.03350 | merely-cites | – | context | Cites ICL for "no overlap means no forgetting". |
| S2-25 | Prospective Learning | De Silva et al. | 2024 | NeurIPS | 2411.00109 | merely-cites | – | context | Contrasts its setting with CL's common-hypothesis assumption. |
| S2-26 | Generative Replay and Multi-steps KD in Class-Incremental Learning | Meng et al. | 2024 | ICAIIIP 2024 | 10.1145/3707292.3707382 | merely-cites | – | context | The Semantic Scholar contexts do not mention ICL explicitly. |
| S2-27 | Solving Continual Offline RL through Selective Weights Activation (VQ-CD) | Hu et al. | 2024 | arXiv | 2410.15698 | merely-cites | – | context | Lists ICL as rehearsal-based (same work as S2-45). |
| S2-28 | A Retention-Centric Framework for CL with Guaranteed Model Developmental Safety | Li et al. | 2024 | arXiv | 2410.03955 | addresses-limitation | L1, L3 | fulltext | Puts "do not regress" constraints on protected tasks of a deep CLIP model. Says ICL is "not implementable for deep learning problems". |
| S2-29 | LoRanPAC: Low-rank Random Features and Pre-trained Models | Peng et al. | 2024 | ICLR 2025 (per S2) | 2410.00645 | addresses-limitation | L7, L6; L5/L3 partial; L10 | fulltext | Exact ICL / Min-Norm on lifted features is numerically unstable. Fixes this with continual SVD truncation and proves training and test MSE bounds (Thms 1–2). |
| S2-30 | Continual Diffuser (CoD) (arXiv version) | Hu et al. | 2024 | arXiv | 2409.02512 | merely-cites | – | context | Same work as S2-12. |
| S2-31 | Emerged Security and Privacy of LLM Agent: Survey | He et al. | 2024 | ACM Computing Surveys | 2407.19354 | merely-cites | – | context | Survey. The context is unrelated to ICL. |
| S2-32 | CL in CNNs with Tensor Rank Updates | Krol et al. | 2024 | IEEE SAM | 10.1109/SAM60225.2024.10636545 | merely-cites | (L8-adjacent method, no ICL engagement) | context + abstract | Grows tensor rank per task, but cites ICL only in "[1]–[4]". I did not read the full text. |
| S2-33 | Theory on Mixture-of-Experts in CL | Li et al. | 2024 | ICLR | 2406.16437 | merely-cites | – | fulltext | Related work, ref. [40]. It mis-states ICL as "assuming i.i.d. data distributions for all tasks". |
| S2-34 | On the Diminishing Returns of Width for CL | Guha et al. | 2024 | ICML | 2403.06398 | merely-cites | – | fulltext | Related-work sentence only. Its result (width has diminishing returns) is a counterpoint to ICL's "wider is better" remark. |
| S2-35 | Last Iterate Convergence of Incremental Methods and Applications in CL | Cai et al. | 2024 | arXiv | 2403.06873 | merely-cites | – | context | Appears in a list. |
| S2-36 | Primal Dual Continual Learning: Balancing Stability and Plasticity through Adaptive Memory Allocation | Elenter et al. | 2023 | arXiv | 2310.00154 | addresses-limitation | L3, L1 | fulltext | Solves the constrained CL problem, which equals ICL when epsilon_k equals the task minimum, by primal-dual methods on deep nets. Uses dual variables to allocate the buffer (Thm 1). |
| S2-37 | Memorization and Generalization of AI Agents: are Continual Learners Robust? | Kim et al. | 2023 | ICASSP 2024 | 2309.10149 / 10.1109/ICASSP48485.2024.10447575 | applies | (claims L10) | fulltext | Thm 1 adopts ICL's shared global-solution assumption ("Motivated by [11]"). Criticizes ICL for needing task identities. |
| S2-38 | Comprehensive Survey of Forgetting in Deep Learning Beyond CL | Wang et al. | 2023 | IEEE TPAMI | 2307.09218 | merely-cites | – | context | Survey summary. |
| S2-39 | Studying Generalization on Memory-Based Methods in CL | del Rio et al. | 2023 | arXiv | 2306.09890 | merely-cites | – | context | Cited for "still an open question". |
| S2-40 | CL in Linear Classification on Separable Data | Evron et al. | 2023 | ICML | 2306.03534 | extends-theory | (L5 context) | fulltext | Prop. 5.5: Fisher-weighted regularization is an ICL for realizable regression. Fig. 5 counterexample: the same weighting fails for classification. |
| S2-41 | Resilient Constrained Learning | Hounie et al. | 2023 | NeurIPS | 2306.02426 | merely-cites | – | fulltext | Ref. [16], inside the list "[5, 6, ..., 24]". |
| S2-42 | Comprehensive Survey of CL: Theory, Method and Application | Wang et al. | 2023 | IEEE TPAMI | 2302.00487 | merely-cites | – | context | Survey; restates ICL's generalization bound. |
| S2-43 | Memory Population in CL via Outlier Elimination | Hurtado et al. | 2022 | ICCVW 2023 | 2207.01145 | merely-cites | – | context | Appears in a list. |
| S2-44 | Rethinking Memory in CL: Beyond a Monolithic Store of the Past | Zhang et al. | 2025 | TMLR | – | merely-cites | – | context | Says ICL provides "PAC-Bayes bounds", which is inaccurate. |
| S2-45 | Tackling Continual Offline RL through Selective Weights Activation (VQ-CD) | Hu et al. | 2025 | NeurIPS | 10.52202/085713-1789 | merely-cites | – | context | Same work as S2-27. |
| S2-46 | CL: Overcoming Catastrophic Forgetting for Adaptive AI Systems | Salwa et al. | 2025 | TechRxiv | 10.36227/techrxiv.173886426.63028528/v1 | merely-cites | – | context | Survey. |
| S2-47 | Concept-Driven Continual Learning | Yang et al. | 2024 | TMLR | – | merely-cites | – | context | Appears in a list of theory works. |
| S2-48 | Model Developmental Safety: A Safety-Centric Method and Applications in VLMs | Li et al. | 2024 | arXiv | 10.48550/arXiv.2410.03955 | addresses-limitation | L1, L3 | fulltext (as 2410.03955 v4) | Earlier title of S2-28; same work. |
| S2-49 | Primal-Dual Continual Learning: Stability and Plasticity through Lagrange Multipliers | Elenter et al. | 2023 | arXiv | 10.48550/arXiv.2310.00154 | addresses-limitation | L3, L1 | fulltext (as 2310.00154 v2) | Earlier title of S2-36; same work. |
| OA-1 | GIScience in the era of AI: research agenda towards Autonomous GIS | (OpenAlex) | 2025 | Annals of GIS | 2503.23633 / 10.1080/19475683.2025.2552161 | merely-cites | – | abstract | The arXiv HTML conversion fails and the PDF text extraction was unusable, so I could not verify the citation context. |
| OA-2 | Out-of-Distribution Generalization in Time Series: A Survey | (OpenAlex) | 2026 | Information Fusion | 2503.13868 / 10.1016/j.inffus.2026.104336 | merely-cites | – | abstract | Survey. arXiv v3 has no ICL reference; the journal version was not checked. |
| OA-3 | Open-world machine learning: A review and new outlooks | (OpenAlex) | 2024 | arXiv | 2403.01759 | merely-cites | – | fulltext | "Peng et al. [398] introduced the concept of an ideal continual learner and established its correlation with existing regulariza[tion ...]". |
| OA-4 | Memory-Statistics Tradeoff in CL with Structural Regularization | Li et al. | 2026 | ICLR 2026 | 2504.04039 | addresses-limitation | L5 (partial), L6 | fulltext (ICLR PDF and arXiv v1) | ICL's full Hessian is too large to store. Storing k eigenvectors gives joint-learning risk times (1 + n/k^alpha) (Example 8). The ICL citation is only in the ICLR version; arXiv v1 does not cite it. |
| OA-5 | Optimal L2 Regularization in High-dimensional Continual Linear Regression | (OpenAlex) | 2026 | ALT | 2601.13844 | merely-cites | – | fulltext | "algorithms (Doan et al., 2021; Peng et al., 2023)". |
| OA-6 | Are Greedy Task Orderings Better Than Random in Continual Linear Regression? | Tsipory et al. | 2025 | NeurIPS | 2510.19941 / 10.52202/085713-5192 | merely-cites | – | fulltext | Ref. [78], in a list. |
| OA-7 | Comprehensive survey of continual learning (Chinese) | (OpenAlex) | 2025 | J. Image and Graphics | 10.11834/jig.240661 | merely-cites | – | abstract (metadata only) | Survey. I could not verify the citation context. |
| OA-8 | Block Acceleration Without Momentum: Optimal Stepsizes of BGD for Least-Squares | Peng et al. | 2024 | ICML | 2405.16020 | merely-cites | – | fulltext | "Alternating projection is also related to ... continual learning (Peng et al., 2023; Elenter et al., 2023; ...)". Does not engage ICL further. |
| OA-9 | Towards Better Adaptation in Post-Training Large Foundation Models (PhD thesis) | Gang Li | 2026 | Texas A&M (OAKTrust) | hdl 1969.1/1612302 | addresses-limitation (inferred) | L1, L3 (inferred from S2-28) | abstract | The thesis abstract describes the retention-centric constrained framework of S2-28. The PDF was not downloadable, so I could not verify the ICL citation context. |

## 5. Deep-read notes (per paper; URLs actually fetched)

### S2-6 PMF-CL (Nair, Eryilmaz, Liu; arXiv 2605.19145 v3, 30 Sep 2026)
I read https://arxiv.org/html/2605.19145.
- **Target.** ICL's shared-minimizer assumption. Fig. 1 contrasts "(a) ICL setting" with PMF-CL: "In most CL scenarios, this assumption would not hold as the tasks could be in conflict." The authors also say "zero-forgetting in general is impossible."
- **Framework.** CL is treated as sequential linearly-scalarized multi-task learning (Defs. 3.1–3.4). Forgetting is F_t(θ) = L_t(θ) − inf L_t (Def. 3.7). What is stored is the "Minimal Sufficient Information" (MSI, Def. 3.8). Algorithm 1 is a generic meta-algorithm and "in general ... not computationally tractable." With preferences α_t = n_t/Σn it equals global ERM (Lemma 3.5) and is independent of task order.
- **Linear regression.** Thm 4.1: the MSI is the economy SVD (V_t^e, Σ_t^e, ỹ_t), of size d r_t − r_t(r_t−3)/2 using Givens rotations, claimed "provably minimal". Thm 4.2 gives the incremental update A_k Δθ_k = α_k V_k Σ_k^2 (ỹ_k − V_k^T θ_{k−1}). Memory switches to a d×d matrix once Σ r_t ≥ d, so memory is O(d^2) and constant in T; this equals block information-form RLS (Plackett). Thm 4.3 gives exact forgetting F_t = (1/2n_t)‖V_t^T A_k^† ν_k − ỹ_t‖², which is Pareto-optimal. The same holds for basis functions and 2-layer ReLU MLPs under the NTK approximation (App. D.1, Lemma D.1).
- **QUB losses (Assumption 5.1).** Thm 5.2 gives the update and Thm 5.3 the bound F_t^(k) ≤ ½(A_k^†ν_k − θ_t^min)^T H_t (A_k^†ν_k − θ_t^min). Multi-class logistic regression uses Böhning's bound (Cor. 5.4), with memory O(Kd + d + d(d+3)/2). A federated extension is in App. F.
- **Open.** "deriving PMF-CL algorithms for more complex models (e.g., standard deep neural networks without the QUB property) and population-level generation bounds" (Conclusion). Memory is still O(d^2).
- **Interest points.** (b) It removes the shared-minimizer assumption exactly for quadratic losses. (c) It does not go below O(d^2), but makes memory independent of T. (e) Zero forgetting only holds if the tasks happen to share a minimizer.

### S2-8 Recovery Guarantees for CL of Dependent Tasks (Peng, Tadipatri, Xu, Eaton, Vidal; arXiv 2604.17578 v2, Apr 2026)
I read https://arxiv.org/html/2604.17578.
- **Critique of ICL (Example 2).** "the bound of every task in Peng et al. (2023a) depends logarithmically on the total number T of seen tasks and thus worsens as T grows", because concentration inequalities are invoked T times. "analyzing dependent data appears to be intractable under the general setting of Peng et al. (2023a)".
- **Model.** y_t = f*(x_t) + v_t and x_t = g_t(x_1, …, x_{t−1}) (Eqs. 1–2), with deterministic nonlinear task dependency such as rotations or permutations. Memory is a fixed index set of stored samples.
- **Assumptions 1–4.** Sub-Gaussian data and noise; bounded realizable parameter set; finite, nondegenerate moments of the "direct difference map" G_{f,t} (κ in Eq. 8); Lipschitz conditions. Every task must store n_t ≥ κ² Õ(p ln T + ln 1/δ) samples.
- **Thm 1 (weighted replay plus data-independent regularizer, Eq. 7).** Error is Õ((ν²(p + ln 1/δ) + poly(σ))/T · max_t w_t/n_t). With w_t ∝ n_t this is Õ(1/Σn_t). Remark 4 compares it to ICL Thm 3: their bound has "Õ(1/T) dependency on T".
- **Thm 2 (knowledge distillation, Eqs. 11/12, β_t = 4^{−(T−t)}).** Past tasks are down-weighted exponentially, illustrating "the limits of regularization-based methods".
- **Thm 3 (data-dependent weights such as dual variables).** Same rate as Thm 1 if W ≤ 1 + 1/(T n_t).
- **L1 partial.** App. A.2, Example 4 shows that task-specific predictors f_t* = f_{t−1}* ∘ h_t with a known invertible h_t reduce to this model.
- **Open (Conclusion).** Arbitrary dependency; the overparameterized regime (needs n_t > p); algorithm-dependent analysis; expansion-based methods.
- **Interest points.** It does not address (a), (c) or (d). For (e) it gives error bounds only, with no zero forgetting.

### S2-19 / S2-10 Mathematics of CL (Peng & Vidal; arXiv 2504.17963 v1) and its IEEE SPM 2026 journal version
I read https://arxiv.org/html/2504.17963. The SPM journal text was not read; Semantic Scholar's open-access link for DOI 10.1109/MSP.2026.3657516 points to this arXiv paper.
- **Setting.** One sample per task, ‖x_t‖ = 1 and rank X_{:t} = t ≤ d (Assumption 1, overparameterized and shared solution).
- **Prop. 1 ("Proposition 5 of [5], Simplified").** ICL update θ^t = θ^{t−1} − (x_t^Tθ^{t−1} − y_t)/‖x̄_t‖² · x̄_t with x̄_t = P_{t−1}x_t.
- **Equivalences.** Thm 5: the ICL iterates equal the Min-Norm solution. Thm 4: APA† equals Min-Norm. ORFit equals the ICL update. Lemma 1: RLS-(β,λ) with β → 0 equals ICL, with P_t = λΦ_t. The authors note "even though the formulation of ICL requires all data, the actual implementation ... needs only to maintain a projection matrix P_t".
- **Deep nets (Thm 6 = Lemma 1 of GP [9]).** Layer-wise gradient projection keeps f^ℓ_{θ^t}(x_i) = f^ℓ_{θ^i}(x_i) for every layer, which is exact zero forgetting on past samples. Caveat: "we often have P_{t−1}^{ℓ−1} = 0 ... no parameters will be updated", and the low-rank GP variant loses Thm 6. This is the clearest statement of capacity exhaustion.
- **Beyond L1.** RLS-(β,λ) "does not assume a shared solution ... computes a (weighted) average" (Fig. 5). D-RLS adds output neurons per new class on pre-trained features (Fig. 6), an expansion driven by classes rather than rank.
- **L9.** Under the linear Gaussian model θ_i = A_iθ_{i−1} + w_i (each task has its own θ_i), Thm 7 shows the KF+RTS smoother gives Σ_{i|t} ⪯ Σ_{i|s} for i ≤ s ≤ t. This is provable positive backward transfer, which ICL lacks (Remark 6 of ICL).
- **Open.** "We have seen several algorithmic ideas for nonlinear models and deep networks; how about theorems (see, e.g., [5, 10])?"
- **Interest points.** (a) GP and linearization for deep nets. (b) RLS and KF. (e) Thms 5 and 6. (c) and (d) are not addressed.

### S2-29 LoRanPAC (Peng, Elenter, Agterberg, Ribeiro, Vidal; arXiv 2410.00645 v3; ICLR 2025 per S2)
I read https://arxiv.org/html/2410.00645.
- **ICL link (Sec. 5).** "Proposition 5 of Peng et al. (2023) gives a method based on SVD to solve ICL ... solving Min-Norm is numerically challenging due to highly ill-conditioned features H_{1:t}".
- **Method.** A frozen pre-trained ViT feeds random ReLU features, followed by a minimum-norm least-squares head on the continually truncated SVD τ_{k_t}(H_{1:t}) (Alg. 1). The top-k_t SVD of B_t = [Ũ Σ̃, H_t] is updated incrementally. Memory is O(2Ec_t + Ek_t + k_t²) (Remark 3).
- **Guarantees.** Under the noisy model Y = W*H + E (Eq. 7, no distributional assumption on H), Thm 1 bounds the training MSE using a_t (cumulative truncated eigenvalues) and γ_t (the ratio of the smallest kept eigenvalue to the largest previously truncated one). Thm 2 bounds the test MSE with an added covariance-estimation term.
- **Evidence.** It handles hundreds of tasks, and zeta = 0 gives near-zero accuracy (Fig. 2).
- **Addresses.** L7 (numerical instability), L6 (noise), L5 (bounded by k_t), L10 (no task identity at test time) and partly L3 (deep features, but the backbone is frozen).
- **Open.** Representation learning, and forgetting that is exactly zero rather than bounded. Code: https://github.com/liangzu/loranpac.

### S2-36 / S2-49 Primal Dual CL (Elenter, NaderiAlizadeh, Javidi, Ribeiro; arXiv 2310.00154 v2, 31 May 2024)
I read https://arxiv.org/html/2310.00154.
- **ICL link.** Problem (P_t) minimizes current-task risk subject to E_{D_k}[ℓ] ≤ ε_k. "If the upper bound is set to the unconstrained minimum ... the solution to problem (P_t) corresponds to an ideal continual learner (Peng et al., 2023)."
- **L1 relaxation.** Assumption 1 requires the pairwise Hausdorff distance between optimal sets to be at most δ. Prop. 1 then guarantees a point within m_k + (T−1)/T Mδ of each task's minimum, so tolerances ε_k = m_k + Mδ are feasible.
- **Algorithm.** Primal-dual SGD over a replay buffer for deep nets (Alg. 1). Dual variables weight the replayed losses and partition the buffer as PB(λ) = |B|(αλ/‖λ‖₁ + (1−α)/t). Sample-level constraints are used for sample selection.
- **Thm 1** (Assumption 2, ν-universal parametrization; Assumption 3, convex Lipschitz loss in function space with strict feasibility): −λ* lies in the ω-subdifferential of the unparametrized value P̃_t(ε). So dual variables measure sensitivity; there is no forgetting or convergence guarantee.
- **Evidence.** Tiny-ImageNet, SpeechCommands and MedMNIST OrganA, via mammoth.
- **Open.** Small buffers and limited capacity degrade the duals (Conclusion). The method does not achieve zero forgetting.

### S2-28 / S2-48 Retention-centric framework / Model Developmental Safety (Li, Yu, Yao, Tong, Liang, Lin, Yang; arXiv 2410.03955 v4, Apr 2025)
I read https://arxiv.org/html/2410.03955.
- **ICL link.** "A recent work [54] has proposed an ideal continual learner that never forgets by assuming that all tasks share the same optimal solution. However, it is not implementable for deep learning problems."
- **Formulation.** MDS (Def. 1) requires L_k(w_new) ≤ L_k(w_old) for every protected task k. This relaxes ICL's "remain optimal" to "do not get worse" and needs no shared optimum. The constraints are data-dependent (Eq. 3/4) and applied to CLIP with a contrastive objective.
- **Lemma 2.** If the empirical constraints hold, then the population MDS holds up to O(n^{−α}) + √(ln(2m/δ)/2n_k).
- **Thm 1.** A stochastic penalty method reaches an ε-KKT point in O(ε^{−7}δ^{−3}) iterations, under Assumption 4 (a PL-type condition on the constraint penalty).
- **Growth.** Each task gets a low-rank head W_k = W + U_kV_k^T; Lemma 4 says this can increase λ_min.
- **Evidence.** BDD100K and Places365.
- **Open.** Constraints are only approximately satisfied, the complexity is slow, and data must be stored per protected task. Code: https://github.com/GangLii/DevSafety.

### S2-40 Evron et al., CL in Linear Classification on Separable Data (arXiv 2306.03534; ICML 2023 per S2)
I read https://arxiv.org/html/2306.03534.
- **Sec. 5.2.** "We present a novel result showing that in continual regression, such weighting schemes prevent forgetting (thus forming an 'ideal continual learner' as defined by Peng et al. (2023))."
- **Prop. 5.5.** With B_t = Σ_{i<t} Σ_{x∈S_i} x x^T there is no forgetting in realizable continual linear regression. Footnote 3 says the same holds for deep linear networks and the NTK regime.
- **Fig. 5 counterexample.** For linear classification the full Fisher weighting reduces to isotropic L2 and does not prevent forgetting.
- **Rest of the paper.** Sequential max-margin implicit bias and rates (Thms 3.1, 4.7, 4.12, 4.15), unrelated to ICL.
- **Assessment.** A minor extension of the theory: it realizes ICL with a regularizer and shows where the equivalence breaks. Storage is still D×D.

### S2-21 Global Convergence of CL on Non-IID Data (Zhu, Liu, Liu, Zhang; arXiv 2503.18511 v1)
I read https://arxiv.org/html/2503.18511.
- **Critique of prior work.** Prior work "assumed the model is noiseless" (Evron; Peng et al., 2023), and "the i.i.d. data assumption is still required in ... (Peng et al., 2023)".
- **Case 1 (common minimizer).** Alg. 1 is a projected second-order update with Q_t = Q_{t−1} + μ² Σ x x^T, for generalized linear models (linear, logistic, saturation). Thm 1: ‖w_m − w*‖² = O(log m / λ_min(m)) almost surely, under Lai–Wei-type excitation. Thm 2: forgetting F_t = L*_t + O(√(log t/t)) and regret L*_t + O(log t/t), almost surely.
- **Case 2 (no exact common minimizer).** True parameters are w_t* = w* + Δ_t with martingale-difference drift (Assumption 3), linear regression only. Thms 3 and 4 give a rate with an extra t^δ factor.
- **Addresses.** L2 (non-i.i.d. data, martingale noise) and L6. L1 only partially: an approximate common minimizer, linear models only.
- **Open.** Nonlinear and deep models, O(d²) storage, and no zero forgetting (the noise floor L*_t remains).

### OA-4 Memory-Statistics Tradeoff in CL with Structural Regularization (Li, Wu, Braverman; ICLR 2026; arXiv 2504.04039 v1)
I read https://proceedings.iclr.cc/paper_files/paper/2026/file/6772e1da38cdf6182c0d28d3f40c2153-Paper-Conference.pdf (raw text extracted) and https://arxiv.org/html/2504.04039.
- **ICL link (ICLR version, related-work appendix).** "Peng et al. (2023) mainly focuses on the optimal solution space ... it is briefly mentioned and proved ... that a full Hessian regularization can fully mitigate forgetting ... we investigate further by characterizing the memory-performance trade-off ... since the Hessian is usually too large to store." arXiv v1 does not cite ICL.
- **Setting.** Two linear-regression tasks with well-specified noise, commuting covariances and a one-hot setting (Assumptions 1–3). GRCL regularizes with a Σ built from k eigenvectors of the first-task Hessian.
- **Thm 2.** Matching upper and lower bounds.
- **Cor. 6.** Keeping all eigen-directions with μ_i ≥ 1/n gives risk at most joint-learning risk, i.e. no forgetting at the statistical level.
- **Example 7.** k-dimensional memory cannot fix k+1 mismatched directions.
- **Example 8.** With μ_i = i^{−α}, risk ≲ joint risk × (1 + n/k^α).
- **Addresses.** L5 partially: memory O(kd) instead of O(d²), but only for 2 tasks and linear models.

### S2-15 Optimal Rates via Increasing Regularization (Levinstein et al.; arXiv 2506.06501 v2, NeurIPS 2025 per S2)
I read https://arxiv.org/html/2506.06501.
- **ICL mention (Sec. 6).** "using the full Fisher matrix from previous tasks requires O(d²) memory in the worst case, but guarantees zero seen-task loss ... (see Proposition 5.5 of Evron et al. and Proposition 5 of Peng et al.)".
- **Own result (Thm 4.6).** Isotropic (O(d)-memory) regularization with a linearly increasing schedule gives E L(w_k) ≤ 20‖w_0 − w*‖²R²/(k+1) under random orderings and joint realizability. This is optimal, but loss is not zero.
- **Classification.** merely-cites. It is the main "O(d)-memory alternative" to ICL; it keeps L1 (joint realizability).

### S2-16 Replay Can Provably Increase Forgetting (Mahdaviyeh et al.; arXiv 2506.04377 v1)
I read https://arxiv.org/html/2506.04377.
- **ICL mention (Sec. 2.1 and related work).** ICL "maintains the shared null space of the previous tasks. Again, storing a null space could take order d² bits of memory." Also: "without knowing the exact constants in the bounds, this result [ICL Thm 3] does not provide much information on replay of fewer number of samples."
- **Own result (Thm 3.2).** In overparameterized noiseless linear regression, replaying one sample can turn O(1/T) forgetting into Θ(1). Thm 3.5 gives an average-case increase.
- **Relevance.** A negative result for cheap replay as a substitute for ICL's O(d²) memory (L5).

### S2-9 Guided Random Projection (Li et al.; arXiv 2603.19145 v1; ECCV per S2)
I read https://arxiv.org/html/2603.19145.
- **ICL mention ([23]).** Motivation only: "scaling up the RPL dimension expands the available null space ... to identify the intersection of task-specific solution spaces", and "practically it yields a highly ill-conditioned random-feature matrix".
- **Method.** Build a random projection layer incrementally on the initialization data, accepting hidden units by a supervisory inequality. Thm 1: residual → 0 as L → ∞. A recursive analytic (ridge) head follows.
- **Relevance.** The width growth is driven by residuals and happens once, not per task. It is tangential to L7 and L8 and makes no forgetting guarantee.

### S2-37 Kim & Saad (arXiv 2309.10149 v2; ICASSP 2024 per DOI)
I read https://arxiv.org/html/2309.10149.
- **ICL use.** "Motivated by [11], we assume that a global solution θ*_t exists for every environment ... If such θ*_t does not exist, memorization would not be feasible."
- **Thm 1.** For λ-strongly convex, L-Lipschitz losses, the probability that every memorized environment is ε-optimal is ≥ 1 − 4|M_t|L²/(λ|B_M|(ε − …)). This is linear in the memory size, worse than ICL's log T.
- **Criticism of ICL.** ICL "require[s] that an AI agent knows when and how task/environment identities ... will change." The paper claims to drop this (L10) but gives no guarantee specific to that.
- **Evidence.** Rotated MNIST.

### S2-14 Continual RL with Online World Models (Liu et al.; arXiv 2507.09177; ICML 2025 per S2)
I read https://arxiv.org/html/2507.09177.
- **ICL use.** Continual Bench arranges tasks spatially, which "ensures the existence of a unified world dynamics, which corresponds to the multi-task solution, a basic assumption for achieving an ideal continual learner (Peng et al., 2023)". Sec. 6.5: "methods based on iterative solution finding from a prior solution subspace (Farajtabar et al., 2020; Peng et al., 2023) may exhaust the solution space quickly".
- **Model.** A Follow-The-Leader ridge model on fixed sparse random features, keeping D×D sufficient statistics (Eqs. 3–4). Thm 1 is a regret bound O(√(K²D log T)).
- **Relevance.** Forgetting-free by construction, task-agnostic, O(D²) memory.

### S2-4, S2-2, S2-3, S2-33, S2-17, S2-34, OA-5, OA-6, OA-8: deep-read, but they only cite ICL in passing
- **S2-4** (https://arxiv.org/html/2606.30559): one mention in the Intro list "algorithmic effects (Doan et al., 2021; Peng and Risteski, 2022; Peng et al., 2023)". The paper is about sequential margin projections in homogeneous nets.
- **S2-2** (https://arxiv.org/html/2610.14787): one related-work mention. The paper gives forgetting bounds for single-pass Shuffle SGD.
- **S2-3** (https://arxiv.org/html/2606.29841): one Intro mention. The paper is a game-theoretic poisoning analysis.
- **S2-33** (https://arxiv.org/html/2406.16437): "[40] propose an ideal CL framework that can achieve no forgetting by assuming i.i.d. data distributions for all tasks". This mischaracterizes ICL, whose key assumption is a shared minimizer.
- **S2-17** (https://arxiv.org/html/2505.22602): cited only as subspace-tracking background [44–47]. Its rank-1-at-a-time error propagation is thematically related to L8 but does not engage ICL.
- **S2-34** (https://arxiv.org/html/2403.06398): "Peng et al. (2023) provides a robust theoretical framework ...". Its theorem, that width has diminishing returns for forgetting in FFNs, qualifies ICL's and LoRanPAC's "wider is better" remark.
- **OA-5** (https://arxiv.org/html/2601.13844 v3): "algorithms (Doan et al., 2021; Peng et al., 2023)".
- **OA-6** (https://ar5iv.labs.arxiv.org/html/2510.19941): ref. [78] in the list "[e.g., 29, 7, ..., 78, ...]".
- **OA-8** (https://arxiv.org/html/2405.16020): one sentence relating alternating projections to CL.

### S2-0 FPLL (Jiao et al.; arXiv 2611.17722): short note
I read https://arxiv.org/html/2611.17722, Sec. V-A only. CL "can be expressed as a bilevel optimization problem [76]". This is used as a distributed adversarial continual-learning benchmark for a federated poly-level solver. It applies ICL's bilevel view and gives no CL guarantee.

## 6. Limitation coverage (per-paper detail)

- **L1 (shared minimizer).** Addressed by PMF-CL: exact for quadratic losses, bounded for QUB losses, with Pareto-optimal rather than zero forgetting. Partly relaxed by PDCL (tolerances plus δ-Hausdorff similarity), MDS (non-increase constraints), Math-of-CL (RLS weighted average; KF with task-specific θ_i), Zhu et al. (linear, martingale drift) and Peng 2026 (known invertible h_t). No citer gives zero forgetting when tasks conflict; PMF-CL argues it is impossible in general.
- **L2 (i.i.d.).** Addressed by Peng 2026 (structured autoregressive dependency) and Zhu 2025 (non-i.i.d., almost-sure, linear only).
- **L3 (deep).** Approximate implementations: PDCL and MDS (primal-dual or penalty constraints on deep nets, no exactness), LoRanPAC (frozen backbone plus linear head), and GP with exact feature invariance (Math-of-CL Thm 6) until the subspace is exhausted. No exact ICL with full plasticity for trainable deep nets.
- **L4 (log T).** Addressed by Peng 2026, Thms 1 and 3 (Õ(1/T)), under the task-dependency model; ln T remains in the sample requirement.
- **L5 (O(n²) storage).** Made T-independent by PMF-CL (O(d²)). Bounded by truncation in LoRanPAC (O(Ek_t + k_t²)). Reduced to O(kd) by Memory-Statistics (2 tasks, linear, with a risk trade-off). Lower-memory alternatives give up zero forgetting (S2-15 isotropic O(d)), and small replay can make forgetting worse (S2-16). Sub-quadratic memory with exact zero forgetting for many tasks remains open.
- **L6 (noise).** PMF-CL, LoRanPAC, Peng 2026, Zhu 2025, Memory-Statistics and the KF part of Math-of-CL all handle noisy models.
- **L7 (SVD numerics).** Addressed by LoRanPAC (continual truncation with error bounds); Guided-RP gives empirical conditioning.
- **L8 (rank-driven expansion).** Not addressed at the theorem level by any citer. The closest work is tangential: D-RLS class-driven neurons (Math-of-CL), per-task low-rank heads (MDS), residual-driven projection-layer growth at initialization (Guided-RP), and tensor-rank increments (S2-32, not read; no ICL engagement).
- **L9 (backward transfer).** Math-of-CL Thm 7 (KF/RTS under a linear Gaussian model), linear only.
- **L10 (task boundaries).** LoRanPAC and the online world model need no task id; Kim & Saad only claim it. Task-agnostic guarantees are open.
