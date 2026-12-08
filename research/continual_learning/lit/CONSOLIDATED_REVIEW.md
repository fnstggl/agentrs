# Consolidated literature review: the state of continual learning relevant to CAM (session 2)

LIT-SYNTH, 2026-12-08 (DIRECTIVE Part 5 §9). This document integrates the five Round-1 literature workstreams, the
ICL citation graph and the lab's KB into one account of the field. It is organised **by mechanism class** (§3) and
**by the seven questions of §9** (§5). It does not replace the team sections; it points into them for depth:

| short ref | file | scope |
|---|---|---|
| **[A §n]** | `lit/A_foundations_theory_analytic.md` | definitions, impossibility, interference geometry, analytic/RLS/Bayesian/kernel CL, null space (theory) |
| **[B §n]** | `lit/B_preservation_replay_biology.md` | regularisation, projection (code-level), replay, LLM continual pre-training, biology |
| **[C §n]** | `lit/C_modular_plasticity_crl.md` | isolation/expansion, routing, compositional CL, plasticity, continual RL, OA world model, causal mechanisms |
| **[D §n]** | `lit/D_llm_ttl_unconventional.md` | test-time learning/fast weights, Nested Learning, LLM parametric writes, editing, sparse/HDC/growth/MDL |
| **[E §n]** | `lit/E_superposition_highdim_memory.md` | capacity (states vs items vs bits), memory layers, superposition, MDL |
| **[ICL §n]** | `lit/ICL_citations.md` | 59-row citation graph of Peng et al. 2023 and the limitation table L1-L10 |
| **[SYNTH]** | this file + `kb/papers_SYNTH.jsonl` (39 records) + `lit/SYNTH_GAPS.md` | this session's targeted gap investigation |

Machine-readable companions: `kb/papers_dedup.jsonl` and `kb/lit_matrix.csv` (LIT-MATRIX, 467 deduplicated papers);
`kb/papers_SYNTH.jsonl` adds 39 records fetched this session (of which 4 re-read or re-verify existing ids:
`knoblauch2020optimal`, `tiwary2008hardness`, `berges2025memorylayers`, `gupta2025lifelongediting`). Claim ids `C-*`, questions `Q-*` and
disagreements `D-*` refer to `kb/claims.md`, `kb/open_questions.md`, `kb/disagreements.md`; new ones proposed by this
team are in `lit/SYNTH_KB_ENTRIES.md`.

## 0. How to read the evidence grades

Every row in §5-§7 carries an **evidence grade** in addition to the README tags:

| grade | meaning |
|---|---|
| **E** (established) | a theorem whose statement and assumptions were read in the source (or proved in this lab, `[THM-ours]` with a proof in `theory/`), **or** an empirical effect reported by ≥ 2 independent groups, or by one group and an independent reproduction, at the stated scale |
| **S** (single source) | one paper / one group / one lab team, not independently reproduced; includes everything read at abstract level |
| **U** (untested) | no evidence found in the ~500 reviewed records nor in this session's targeted searches (search coverage stated) |
| **X** (contradicted) | claim checked against the original source or code and found unsupported or false |

Privileged-information qualifiers, written in braces after a result: **{ID-test}** task identity at test time;
**{bnd}** task boundaries (or task identity) at training time; **{arch}** access to a raw archive / replay buffer;
**{struct}** mechanism identity, parent sets, a compositional graph or a context code given to the learner;
**{frozen}** a frozen (usually pre-trained) feature extractor; **{reward}** the planner is given the task reward.
A result without qualifiers used none of these. "Read: full / abstract / code" says how deeply the source was checked;
abstract-level items are never graded E on their own.

---

## 1. Summary: what the field has and has not shown

1. **Every exact retention result in the literature is one of three constructions, and each moves the hard problem
   somewhere else** [E]. (a) *Exact sufficient statistics of a convex objective on a fixed feature map* (RLS/ridge,
   Kalman with no drift, ACIL/RanPAC/OA dense solve): exact **joint-training equivalence**, which is not per-task
   retention and says nothing about representation learning [A §4-5, C §3; C-A-1, C-RETG-5]. (b) *Layer-wise
   null-space constraints on the realised update* (OWM/GPM/Adam-NSCL lemma, AlphaEdit, Math-of-CL Thm 6): exact
   outputs on the **stored/spanned inputs only**, with a capacity of (input width − protected rank) per layer
   [A §6, B §2.3, D §3.4, ICL L3; C-B-6, C-ICLMATH-4/5]. (c) *Structural isolation* (PNN, PackNet, supermasks,
   codebooks, frozen-backbone side memories): exact **while the route is correct**, at growth per task/item
   [C §2.1, D §4; C-LITC-6, C-LITC-12]. No reviewed method gives a retention guarantee for a jointly learned nonlinear
   representation without task labels.
2. **The router is where label-free retention fails** [E]: class-incremental learning = within-task prediction ×
   task-id prediction, and task-id prediction is OOD detection (Kim et al. 2022, THM-src); regularisers collapse to
   fine-tuning when context must be inferred (van de Ven et al. 2022, EMP-src, multiple benchmarks) [B §5, C §2.3].
3. **Replay (with an archive) is the empirical frontier at every scale tested** [E, {arch}]: Class-IL benchmarks,
   compute-budgeted online CL, and LLM continual pre-training where 5-25 % replay + LR re-warming matches retraining
   on the union at 405M-10B (Ibrahim et al. 2024; Abbes et al. 2025) [B §3-4].
4. **Sparse addressing reduces interference at LLM scale but does not remove it** [E for "reduces" (≥ 3 independent
   lines), S for each number]: sparse memory fine-tuning 11 % vs 89 % (full FT) held-out loss after 1000 facts; sparse
   codes, fly model, SDM, Delta N-gram, MEMOIR converge on "stable encoder → sparse keys → local value writes"
   [D §3.3, E §3]. Interference returns through shared hub rows, normalisers, optimiser state and encoder drift
   [D §0.4, C-LITE-6, C-LITD-4].
5. **Exact local writes do not compose indefinitely** [E]: sequential ROME/MEMIT collapse (two independent
   studies); AlphaEdit's protected-key null space extends the regime (2,000 edits in the paper) but an **independent
   reproduction finds degradation from ~5,000 edits** and failure on architectures with post-FFN normalisation or
   fused projections [SYNTH: suresh2026alphaeditrepro]. The editors that reach 10^4-10^6 edits do so by norm/whitening
   control (bounded, not exact) or by isolation in growing codebooks [SYNTH: gu2026ultraedit, ma2026stableedit,
   fang2026horen].
6. **Test-time-training / fast-weight models (Titans, TTT, ATLAS, Miras, Nested Learning/Hope) do not demonstrate
   persistent learning**: their written state is reset per sequence and slow weights are frozen [E: paper + code,
   C-LITD-1]; Nested Learning's continual-learning evidence is in-context and no cross-context or restart
   evaluation exists among its 60 citers (OpenAlex, 2026-12-08), nor official code [SYNTH; D-LITD-1 stays open].
7. **Hard limits** [E]: single-pass CL needs Ω(kdb/ε) bits (Chen et al. 2022); bounded exact summaries exist only for
   exponential-family/conjugate models (Pitman-Koopman-Darmois); optimal CL requires perfect memory (Knoblauch et al.
   2020, Thm 2); durable retrievable information is ≈ 1-5 bits per trained parameter whatever the dimension
   [A §2, E §0-2]. **The NP-hardness of optimal CL is narrower than cited** [X for the polytope branch]: Tiwary
   2008 proves hardness of computing/verifying intersection representations, not of deciding emptiness, so
   Knoblauch's own Example 1 is LP feasibility (polynomial); only the tropical-hypersurface branch (Theobald 2006,
   NP-complete for an unbounded number of hypersurfaces) survives, with a premise no model is shown to meet
   [SYNTH §4.2; settles D-A-1 / D-ICLMATH-3].
8. **Exact protection in fixed capacity provably consumes plasticity** [E]: protected-rank counting (each exactly
   protected linear site absorbs at most its input width), Math-of-CL Thm 6 ("no parameters will be updated"),
   and the Shan-Li-Sompolinsky phase with zero forgetting but diverging new-task error
   ("catastrophic anterograde interference", PNAS 2026) [A §3.4, ICL L3, E §7.5].
9. **Plasticity loss is real, multi-causal and fixed only by moving parameters toward a fresh state** (CBP, ReDo,
   S&P, L2-init, resets), i.e. the opposite of protection [E: Dohare (Nature), Abbas, Lyle; C §2.6].
10. **Growth that tracks mechanisms rather than tasks, and generalisation to novel combinations, are shown only when
    the structure is supplied** (known compositional graph, finite set of recurring models, mechanism codes)
    [E for the conditional statement, {struct}; C §2.2, 2.4; IMPL-W C-IMPLW-3/4; X3 C-X3-9/10]. End-to-end learned
    modular systems do not reliably discover the generating modules (Mittal et al. 2022; Csordás et al. 2021;
    Rosenbaum et al. 2019) [S each, E jointly; SYNTH].

**The seven questions in one table** (details §5):

| # | question (§9) | answer | grade |
|---|---|---|---|
| 1 | exact/bounded behavioural retention without task labels | **Yes only for (i) joint-equivalent linear readouts on frozen features (not per-task retention), (ii) exact locality for inputs outside edit radii / owned slots, (iii) log-loss regret for recurring piecewise-stationary sources (Forget-me-not).** No guarantee for task-free nonlinear learners; per-task retention without labels is bounded by OOD/task inference quality | E for (i)-(ii) as constructions; S for (iii); U for nonlinear |
| 2 | continually learned nonlinear representations without destructive drift | **Only with an archive (replay; LLM CPT matches retraining) or on protected/stored inputs (null-space lemma, multi-head).** No archive-free method keeps a learned encoder's old function on unseen old inputs | E {arch}; E (stored inputs only); U otherwise |
| 3 | generalisation across genuinely novel task combinations | **Shown for unseen combinations of known components when the compositional structure is given or matched** (first-principles theory; SF/GPI; LMC module composition {bnd}; two independent lab teams' factored mechanism libraries); learned modularity fails at it; new components are not addressed | E {struct} (theory + two lab teams; external empirical lines S); U without structure |
| 4 | sublinear growth in structured environments | **Yes with given structure or a finite recurring set** (CSP {ID-test}, Mendez {struct}, Li et al. MoE theory); learned triggers give constant-factor savings; **impossible without structure** (lower bounds) | E {struct}; S learned |
| 5 | persistent neural learning across independent sessions | **Trivial for any weight update that is checkpointed; untested as a protocol** (restart + retrieval disabled + cumulative gain). TTT/fast weights reset by design. Sequential parametric fact writes decay fast without protection (1 % recall after 20 writes, repeated statements) | E (TTT resets); S (LLM write studies); U (restart protocol) |
| 6 | exact protection without loss of plasticity | **No in fixed capacity (provably).** With growth, yes by isolation + routing, at per-task/per-item growth; relaxations trade exactness for plasticity | E (impossibility in fixed capacity); E (isolation with growth); U (bounded-growth exact + plastic) |
| 7 | scalable mechanism discovery rather than mechanism-specific memorisation | **Not demonstrated at scale.** Small-scale label-free specialisation (ICM, RIMs, CDL, DreamCoder, VASE); counter-evidence from modularity audits; growth triggers detect input novelty, not changed mechanisms | S (small scale); U (scale) |

---

## 2. A common frame

### 2.1 What is being retained: four non-equivalent definitions [A §1]

(1) criterion satisfaction on every past task (Knoblauch; ICL's K_t); (2) loss of the current iterate on seen tasks
(Evron, Lin); (3) prediction drift on old inputs (Doan; Adam-NSCL); (4) **joint-training equivalence** (ACIL,
RanPAC, AFL, OA dense solve). (4) does not imply (2) or (3) whenever capacity is shared [E: ACIL reports F = 2.75 %
on ImageNet-1k with exact joint equivalence (EMP-src); C-RETG-5 THM-ours/EMP-ours]. (1) and (2) can both be zero only
under a shared minimiser (ICL Assumption 1) [THM-src]. Under contradiction or drift, zero forgetting of predictions is
the wrong objective; measure against a joint/Bayes reference under a declared drift model (C-THEORY-13, D-THEORY-2;
PMF-CL: "zero-forgetting in general is impossible" for conflicting tasks [ICL §5 S2-6]). Every claim in §5 states
which definition it uses.

### 2.2 Three axes that decide what a result means

| axis | values seen in the literature | why it matters |
|---|---|---|
| task identity | {ID-test} > {bnd} > inferred > none | Task-IL with {ID-test} is "nearly solved by everything, including EWC" [B §5]; GPM/Adam-NSCL/XdG/PackNet "zero forgetting" numbers are {ID-test} oracle-routing numbers [D-B-2] |
| memory access | raw archive {arch} / sufficient statistics / generated data / nothing | replay is the frontier only because it optimises an estimate of the joint objective; exact statistics are joint-equivalent only on fixed features [A §5.2]; Chen et al.'s bound forbids exact single-pass sublinear memory in general [A §2] |
| privileged structure | {frozen} encoder; {struct} graphs, codes, parent sets; {reward} | analytic exactness is always relative to a {frozen} map [C-A-1]; compositional generalisation and mechanism-tracking growth appear only with {struct} [C §2.2] |

### 2.3 Where learned information lives after the episode (persistence) [D §1]

L0 context/external store; L1 per-sequence fast weights reset to a learned initialisation (Titans, TTT, ATLAS,
Miras, TTT-E2E, In-Place TTT, Hope's fast levels); L2 isolated parametric artifacts + routing (adapters,
supermasks, codebooks, side memories); L3 writes into shared weights (fine-tuning, editing, sparse memory FT);
L4 structural accumulation (frozen new units/abstractions). Only L3 and L4 are cumulative parametric learning in the
DIRECTIVE's sense; L2 is parametric but accumulates only as a growing set of items and moves the problem into
routing [D §1].

### 2.4 Three capacities that must not be conflated [E §0]

(A) representable/addressable states, exp(Θ(ε²d)) [THM-src: JL and its tightness]; (B) items retrievable from one
superposed vector, ≈ d / (4 ln(m/2ε)) average case, O(s² ln m) worst case [THM-src]; (C) durable information in
parameters, ≈ 1-5 bits per trained parameter [E: Collins et al., Allen-Zhu & Li, Morris et al.; Keeler's
"same constant" theorem]. High dimension buys addressing, not storage (D-LITE-1, reconciled).

---
## 3. The field by mechanism class

Each class: what it guarantees and under which assumptions, the largest scale at which it was tested, where it fails,
and where the depth is. Grades as in §0.

### M1. Exact sufficient statistics on a fixed feature map (analytic CL, RLS, Kalman, FTL world models)

- **Guarantee** [E, THM-src + EMP-ours]: with z = φ(x) fixed and square loss, A = λI + Σzzᵀ, B = Σzyᵀ give the joint
  ridge solution at every step, order-invariant and shard-mergeable (Plackett; ACIL Thm 1; AFL; OA Eqs. 3-4)
  [A §4.1, §5.1]. The lab reproduced this to tolerance over 84 configurations up to 2·10⁵ samples and cond ≈ 2·10⁷
  (E-A1, float64) and over 1,000 ICL tasks (C-ICL-3). The Bayesian reading (Kalman with no drift = exact Bayesian
  linear regression) and its exponential-family limit (one natural-gradient step is exact only for conjugate pairs)
  bound where replay-free exactness can exist at all [A §4.2; C-A-11].
- **Assumptions that are easy to miss** [E, CODE]: the comparator is ridge on a {frozen} map (ACIL freezes after
  base training, RanPAC after first-session PETL, OA never trains its encoder) [A §5.2; C-A-1]; every quantity
  entering the solve must be fixed in advance (RanPAC re-selects λ from the current task, `RanPAC.py:138-150@cf4b301`;
  DS-AL's compensation stream is not phase-invariant, D-A-2) [A §5.3]; numerics (float32 covariance-form RLS,
  ill-conditioned random-feature Gram matrices — LoRanPAC) [A §5.5; D-COORD-1, E-A1b].
- **Scale**: ImageNet-1k class-incremental (ACIL, d_fe = 8,192), 7 CIL datasets (RanPAC, M = 10⁴), 6-task Meta-World
  Continual Bench (OA, D = 24,300, 7 seeds), hundreds of tasks (LoRanPAC) [EMP-src]. Independent CPU reproduction of
  OA's mechanism in the lab: final normalised return 0.915 with mean forgetting 0.020 on a 20-task objective-shift
  stream {reward} (C-IMPLW-7); the deep-model forgetting gap appears only under state-visitation shift, where
  MLP + reservoir replay matches the FTL models (C-IMPLW-9).
- **Fails**: per-task retention under shared capacity (F > 0 in ACIL; C-RETG-5), averaging of conflicting regimes
  (C-X3-5, C-IMPLW-6: exact FTL cannot revise a changed mechanism, R² 0.32), no representation learning, O(d²) state
  (537 MB at d = 8,192; 4.7 GB at OA's D) [A §5.4; C-A-9], and feature growth needs the raw archive for exact backfill
  (C-THEORY-14, C-ICLMATH-11).
- **Status**: the strongest exact component the literature offers; established as a *head* on a fixed or versioned
  encoder; its regret theory (OA Thm 1) does not certify non-forgetting under task shift [D-LITC-1, reconciled §6].

### M2. Layer-wise null-space / input-space constraints on the realised update

- **Guarantee** [E]: if each layer's realised displacement annihilates that layer's protected inputs (biases
  augmented or frozen, normalisation frozen), outputs on all protected samples are unchanged, by induction over layers
  (Adam-NSCL Lemma 1/2, THM-src; Math-of-CL Thm 6 = GPM lemma, THM-src; C-ICLMATH-4, C-H3-1 THM-ours/EMP-ours). The
  same d×d input covariance is the RLS statistic of M1, so M1 and M2 share one object [A §6, B §9.3]. AlphaEdit
  applies the same constraint inside LLM MLPs on 100,000 sampled preserved keys (eigenvalue threshold 1e-2) [D §3.4].
- **What it does not give** [E]: nothing off the protected set (C-ICLMATH-5; ICL-MATH E2: 192/200 runs raise held-out
  old-task error; H3: protected probes exact while worst-task accuracy falls 13-35 points); raw-gradient projection
  before Adam/momentum breaks it (official/reference code that does this: GMvandeVen A-GEM/OWM, Avalanche GEM script,
  SGP without `--custom_adam`; C-B-9, C-H3-2); published implementations use thresholded null spaces, drifting BN
  (Adam-NSCL) or transductive BN (GPM) and are evaluated {ID-test} multi-head [B §2.3; D-B-2, D-B-3].
- **Saturation** [E]: capacity per site = input width − protected rank; GPM raises its energy threshold per task;
  Math-of-CL: "we often have P = 0 … no parameters will be updated"; H3 measured ≈ width+1 facts per 128-wide site
  (C-H3-3). At LLM scale, the independent AlphaEdit reproduction finds stable metrics at 2,000 edits and ~48-49 %
  CounterFact efficacy (≈ chance) at 5,000 edits on four models, and outright failure on Gemma2 (post-FFN RMSNorm) and
  Phi3 (fused projections) [S, read: HTML; SYNTH suresh2026alphaeditrepro]. Relaxations (AdNS low-rank null space,
  SGP attenuation, TRGP/CUBER reuse) trade exactness for plasticity [B §2.3; SYNTH kong2022adns].
- **Status**: the only exact mechanism for shared nonlinear networks; exact only on the protected set and only until
  saturation. In DIRECTIVE §5.2's terms, it preserves explicitly stored samples, which does not solve the target
  problem.

### M3. Parameter and functional regularisation; approximate Bayesian filtering

- EWC/SI/MAS are one √Fisher family (Benzing) with no bound; EWC's per-task penalties double-count (Huszár, D-B-1)
  [B §1]. In Class-IL they are indistinguishable from fine-tuning (Split CIFAR-100: EWC 8.24, SI 8.10, none 7.71,
  joint 49.78) [E: van de Ven et al. NMI 2022 plus Lesort's argument; C-B-1]. Implementations disagree on the Fisher
  and Avalanche reports non-reproduction (C-B-14).
- Functional regularisation (LwF, FRCL, FROMP, DER logits) helps when input distributions overlap; FROMP is below
  plain ER in Class-IL [B §2.1].
- Replay-free Bayesian filters (Kalman readout with learned drift γ, LoFi, BONG, VCL, BGD/FOO-VB) are exact only in the
  linear-Gaussian/conjugate case; their value for CAM is calibrated uncertainty and a principled drift parameter, not
  retention [A §4.2; SYNTH zeno2021foovb]. FOO-VB is the strongest archive-free task-agnostic Bayesian baseline found
  [S, abstract].
- **Status**: baselines, not candidates [E].

### M4. Replay, rehearsal and consolidation

- Plain replay is the most robust family in every scenario and under compute budgets (Prabhu et al. 2023: no method
  beats uniform sampling from memory) [E, {arch}; B §3]; GDumb (retrain from scratch on a balanced buffer) matches CL
  methods, so any claim must beat "retrain on the archive" at matched storage/compute [B §3].
- LLM continual pre-training: replay + LR re-warm/re-decay matches retraining at 405M and 10B (weak shift; single
  seeds; Ibrahim et al. TMLR 2024); cheap Reptile interpolation adds benefit 99M-6B (Abbes et al. CoLLAs 2025)
  [E as a pair, {arch}; C-B-4, C-B-5].
- RL: CLEAR (behavioural cloning on replay), Continual-Dreamer (persistent reservoir) retain through the buffer, not the
  network (C-LITC-14) [C §2.7].
- A **stability gap** (transient forgetting after task switches) appears for ER, GEM, EWC, SI and LwF, and even for
  exact incremental joint training (De Lange et al. ICLR 2023; Hess et al. 2023) [S: many methods/benchmarks but one
  research group (van de Ven/Tuytelaars co-authors on both); C-B-12]; worst-case per-update retention needs hard
  constraints or "evaluate before commit".
- "Sleep"/consolidation: Behrouz et al. 2026 (the Nested Learning authors) move to distillation into a larger network
  + RL "dreaming" with replay [S, abstract; D §2]; biological replay evidence is moderate and helps rehearsal more than
  it replaces it [B §7].

### M5. Structural isolation and growth

- Exact by construction when the closure (inputs, normalisation statistics, route, numerics) is fixed: PNN, PackNet
  (code freezes biases and BN), HAT, SupSup GG, CSP, cascade-correlation, GradMax function-preserving insertion
  [E, {ID-test} for the task-indexed ones; C §2.1, D §4].
- Label-free variants: SupSup GN infers among 2,500 permuted-MNIST masks by entropy (degrades for similar tasks);
  GRACE substitutes values only inside deferral radii (exactly unchanged outside) [PR]; HoReN codebook editor reaches
  50K sequential edits (frozen base, growing codebook) [S, abstract; SYNTH]; MemSFT keeps the backbone frozen and
  routes between it and a domain memory at up to Qwen3-235B [S, abstract; SYNTH]. Growth is per task/item; retention
  moves into the router.
- Growth itself is not free plasticity: newborn units are "forward-active yet backward-starved" in trained networks
  [S, abstract; SYNTH lillo2026growth].

### M6. Sparse addressing and memory layers

- Product-key memory decouples parameters (N·d_v) from compute (O((√N + k²)d_q)); factual QA scales with memory size
  to 64M keys (Memory Layers at Scale, **ICML 2025, PMLR 267:3831-3842**, verified this session; resolves the
  LIT-MATRIX venue conflict) [E for the architecture, S for the numbers; E §3.1].
- **No structural protection in the released training code** (AdamW decay 0.1 on all value rows, momentum, dense
  query/keys/readout drift, one value pool for 3 layers) [CODE `facebookresearch/memory@7f85280`; C-LITE-6, C-H2-4].
- Sparse memory fine-tuning (TF-IDF top-t slots, SGD, rest frozen): 11 % vs 89 %/71 % held-out NQ loss after 1000
  TriviaQA facts at 1.3B, boundary-free; naive memory-layer FT still forgets [S, read: full; C-LITD-3, C-LITE-7].
  Partial replications on a retrofitted 0.5B model and on MedMCQA (forgetting within ~1 point, smaller gains) [S,
  abstract]. Delta N-gram: forward-only sparse patch over an immutable table, −0.3 to −0.5 pp vs −7.3 pp over 35,000
  writes, but hub rows grow 4-12× and cause 33 % general-input drift [S; C-LITD-4]. MEMOIR (NeurIPS 2025): sample-
  dependent sparse masks confine each edit to a distinct subset of a residual memory; retrieval by mask overlap;
  thousands of edits [S, abstract; SYNTH].
- **Exact version** (frozen addressing for protected inputs, frozen readout, no decay/momentum on owned rows, write
  masks) is bitwise invariant in the lab (H2: 0/895,063 probe failures, C-H2-1; H3 slot protection, C-H3-5) but its
  generalisation is far below analytic learning (C-H2-7; DIRECTIVE §5.4). This is the experiment D-LITE-2 asked for,
  run at toy scale.

### M7. Superposition, HDC/VSA and associative memories

- Interference law: K keyed models in M dims interfere with relative std ≈ √((K−1)/M); the key is needed at test
  [E: Cheung et al. NeurIPS 2019 (venue verified via OpenAlex this session) + C-H3-6 THM-ours/EMP-ours].
- Exactly interference-free superposition ⇔ linearly independent bound subspaces, Σ r_s ≤ D: keys add no exact
  capacity beyond the null-space budget (C-H3-7) [THM-ours]; random-crosstalk exactness costs only ln(1/ε)
  dimensions, worst-case O(s² ln m) [THM-src; E §2.2].
- HDC continual-learning claims are prototype accumulation on fixed encodings (C-FSCIL: 423 novel on 1,200 base
  classes, < 1.6 % drop) or weight superposition with task keys; no HDC result learns new nonlinear features without
  interference [S as an absence over LIT-D's search; C-LITD-8].
- Modern Hopfield / dense associative memories reach exponential pattern counts by storing patterns explicitly
  (episodic in persistence) [E; E §2.3].

### M8. Routing and context inference without labels

- Theory: CIL ≡ WP × TP and TP ≡ OOD detection (Kim et al. NeurIPS 2022) [E, THM-src]; a continually trained MoE gate
  must stop updating after O(M) rounds to converge (Li, Lin & Duan ICLR 2025; tasks from N fixed linear models)
  [S, THM-src; C-LITC-11].
- Practice: reconstruction/density routers (Expert Gate, LMC, CoPE's per-task VAEs, CN-DPM) inherit density-based OOD
  weaknesses; several "task-agnostic" numbers rely on task-pure test batches (L2P batch-majority prompt vote, LMC batch
  z-score) [CODE; C-LITC-7/8].
- **Bayesian change-point and nonparametric mixtures** (this session; the thinnest directive topic in LIT-MATRIX):
  BOCPD (Adams & MacKay 2007, in X2's KB) is used in CL as a differentiable run-length posterior around a meta-learner
  (MOCA, NeurIPS 2020) — no recurrence memory, a return to an old task is a new run; CRP/DP mixtures add the memory:
  Jerfel et al. (NeurIPS 2019, DP mixture of hierarchical-Bayes initialisations), Nagabandi et al. (ICLR 2019, CRP
  over dynamics models, in LIT-C), LLIRL (TNNLS 2021, CRP mixture of environment models with online EM — old models
  also adapted, so no retention guarantee), CN-DPM (ICLR 2020, DP over experts, task-free). The **Forget-me-not
  process** (Milan et al., NeurIPS 2016) is the only reviewed method with a guarantee in this class: a log-loss
  regret bound for piecewise-stationary sources with recurring segments, reusing stored segment models without labels
  [S, abstract]. IBP priors set expansion size (H-IBP, UAI 2021; IBP weight-factor dictionary, AISTATS 2021) [S].
  None of these has been run at scale on a shared learned representation; their retention is "a stored model per
  discovered regime" (isolation, M5) plus inference [SYNTH].
- Feedback-based routing: OWL (AAAI 2022) selects among task heads by a bandit on environment reward — the only
  label-free router that can separate same-input/different-outcome regimes, because it routes on outcomes, not inputs
  [S, abstract; SYNTH]. LILAC (ICML 2021) infers a latent environment variable for off-policy RL [S].
- Lab: X3's versioned factored mechanism library proves a context-conditional retention invariant (error ≤ old error +
  P(misidentification)·L_max) and a false-spawn bound e^{−τ} for change-point spawning under well-specification
  (C-X3-2, C-X3-4) [THM-ours, single team]; its empirical routing used observed context codes in parts.

### M9. Plasticity maintenance

- Phenomenon [E]: Dohare et al. (Nature 2024: 2,000-task continual ImageNet 89 % → 77 %, up to 25 % dead units in
  online permuted MNIST), Abbas et al. (2B-frame Atari cycles), Lyle et al. (several independent causes; LayerNorm +
  weight decay robust), Kumar et al. (implicit under-parameterisation) [C §2.6]. ViTs: re-initialisation methods
  fail to restore plasticity, update-regulating optimisers help [S, abstract; SYNTH citer list: "Vision Transformers
  that Never Stop Learning"].
- Remedies (CBP, ReDo, S&P, L2-Init, soft reset, UPGD, plasticity injection) all move parameters toward a fresh state;
  function-preserving variants are exact only at the moment of recycling [E; C §2.6; C-LITC-13]. CBP code caveats:
  maturity-key bug, "stable rank" = srank_0.01 (C-LITC-9), mean-activation transfer adds 0 (D-IMPLN-1).

### M10. Multi-timescale, fast-weight and test-time-learning architectures

- Titans/ATLAS/Miras/TTT/TTT-E2E/In-Place TTT: per-sequence state reset from M_0/W_0, slow weights frozen
  [E: papers + code `titans_pytorch/neural_memory.py:605-607@35a549f`; C-LITD-1]. Removing the reset turns them into
  unprotected L3 learners with a decay gate [HYP, D §2]. TTT-with-KV-binding ≈ learned linear attention (ICML 2026;
  D-LITD-3) does not change the persistence verdict.
- Nested Learning/Hope (NeurIPS 2025): CMS levels update at their own frequencies; the continual-learning argument
  (§7.1, "circles back") is informal; experiments are in-context; Hope is an architecture inside that paper (no
  separate record exists, by design) [E for "no guarantee, no cross-context test"; C-LITD-2]. This session: 60
  OpenAlex citers (to 2026-12-03) contain applications, positions ("Lifelong in-context learning requires parametric
  attention", 2606.25342) and test-time memory variants, but **no cross-context or restart evaluation of CMS**; GitHub
  has only unofficial reproductions (largest: kmccleary3301/nested_learning) [SYNTH].
- Benna-Fusi coupled multi-timescale synapses are the only multi-timescale model with a capacity analysis: near-linear
  capacity, power-law (never zero) forgetting for random memories [E, THM-src; C-B-15, C-LITD-11, C-LITE-10].

### M11. Compositional structure, mechanism discovery, MDL

- Compositional lifelong learning (Mendez & Eaton ICLR 2021; modular lifelong RL ICLR 2022; CompoSuite CoLLAs 2022;
  LPG-FTW): assimilation (fit structure over frozen components) before accommodation (adapt components) improves
  stability and forward transfer; task identity / structure given {bnd}{struct} [E for the protocol at small scale;
  C §2.4].
- Theory of novel combinations: compositional generalisation follows from training support + an architecture that
  matches the generator's composition (Wiedemer et al. NeurIPS 2023) [S, abstract; SYNTH].
- Label-free mechanism specialisation: competing experts on transformed MNIST (ICM, ICML 2018), RIMs, NPS, CDL
  (CMI-tested parents, ICML 2022), modular networks (Kirsch et al. NeurIPS 2018) — small scale, numbers of
  mechanisms fixed a priori [S each; C §2.8].
- Counter-evidence: end-to-end modular systems are sub-optimal at discovering known modular structure (Mittal et al.
  NeurIPS 2022), standard networks do not reuse submodules (Csordás et al. ICLR 2021), routers and modules co-adapt
  badly (Rosenbaum et al. 2019), seq2seq models fail systematic composition (SCAN, ICML 2018) [S each, E jointly for
  "modularity is not discovered for free"; SYNTH].
- MDL: prequential code length = cumulative online log-loss, penalising forgetting and slow learning together
  (Blier & Ollivier NeurIPS 2018); library learning under MDL that never deletes abstractions (DreamCoder PLDI 2021;
  Stitch 3-4 orders faster; LILO) [D §4, E §5]; VASE (NeurIPS 2018) uses MDL both to detect distribution shift and to
  allocate spare latent capacity while protecting learned latents [S, abstract; SYNTH]. ICL's "new knowledge = new
  parameters = rank of the novel residual" (Remark 4) is the linear special case; no citer turned it into a nonlinear
  architecture (ICL L8) [ICL §3.5].

---
## 4. Theory: what cannot be had, and one corrected citation

### 4.1 Limits that constrain every architecture

| result | statement and assumptions | grade |
|---|---|---|
| Single-pass memory lower bound (Chen, Papadimitriou & Peng 2022) | some class of VC dim 2d over b-bit points needs Ω(kdb/ε) bits for any (ε, 0.01) continual learner over k+1 realisable tasks, even improper; c passes reduce it to (k/ε)^{2/c}·d·b·poly | E, THM-src [A §2; C-A-3] |
| Bounded exact summaries | fixed-size sufficient statistics exist (regular, parameter-independent support) iff exponential family (Pitman-Koopman-Darmois, secondary source); one unit-lr NGD step is exact Bayes only for conjugate pairs (BONG Prop 4.1) | E, THM-src [A §2, §4.2] |
| Optimal CL has perfect memory (Knoblauch et al. ICML 2020, Thm 2/Cor 2) | under storage efficiency, information efficiency and finite identifiability, the carried state must reconstruct a point of every still-feasible equivalence class | E, THM-src [A §2] |
| Linear sequential fitting without statistics (Evron line) | forgetting can approach total for tasks seen once (1 − sup F ≤ O(1/√k)); vanishes only with recurrence or random order, at polynomial rates; increasing regularisation reaches O(1/k) with a known horizon | E, THM-src [A §3.2; C-A-5] |
| Anterograde interference (Shan, Li & Sompolinsky PNAS 2026) | multi-head deep nets with a weight-perturbation penalty have a phase with zero forgetting and diverging new-task error (1 < α < α_c) | E, THM-src (replica-type theory, N→∞) [A §3.4; C-A-4] |
| Exact protection capacity | each exactly protected linear site absorbs at most its input width in independent directions; GP/ICL deep construction stops updating once spanned | E, THM-src (Math-of-CL Thm 6 caveat) + THM-ours (C-H3-3/4, C-ICL-9) [ICL L3, E §7.5] |
| Durable capacity | ≈ 1-5 bits per trained parameter; stored information ∝ connections with the same constant for SDM/Hopfield/higher-order (Keeler) | E [E §2.3-2.4; C-LITE-2] |
| Palimpsest retention | unprotected online learning on bounded synapses keeps O(log N) memories; cascade √N; Benna-Fusi ~N/log N, power-law forgetting | E, THM-src [B §7; C-B-15, C-LITE-10] |
| CIL decomposition | class-incremental accuracy is bounded by task-id prediction, equivalent to OOD detection | E, THM-src [C §2.3] |

### 4.2 Settled: what "optimal continual learning is NP-hard" actually rests on (D-A-1, D-ICLMATH-3)

The lab had two open disagreements (D-ICLMATH-3 against Peng et al. 2023 §2.1; D-A-1 against Knoblauch et al. 2020)
on whether deciding that a new task is jointly satisfiable is NP-hard. LIT-SYNTH fetched and read the three sources
[read: full text of Knoblauch Thm 1, Lemma 2, Props 1-4, Example 1 (ar5iv 2006.05188); body text of Tiwary 2008
(author PDF); Theobald 2006 Thms 3.1-3.3 (arXiv math/0411012v2); Peng et al. 2023 §2.1 (arXiv HTML)].

1. **Knoblauch et al.'s chain** [THM-src]: Lemma 2 (via Props 1-2): an optimal CL algorithm finds θ ∈ A∩B with
   A ∈ SAT_∩, B ∈ SAT_Q, hence decides whether A∩B = ∅. Prop 3: if SAT_Q or SAT_∩ contains all tropical hypersurfaces
   or all polytopes, this decision problem is NP-complete — proof: "a simple application of the results in Theobald
   (2006)" (tropical) and "Tiwary (2008a) and Tiwary (2008b)" (polytopes). Example 1: a linear model with the
   criterion |y_i − θᵀx_i| ≤ ε for all i makes SAT a polytope given by 2n_t half-spaces.
2. **Tiwary 2008 proves something else** [THM-src, body text]: every hardness theorem is a representation problem —
   enumerating facets of a Minkowski sum (Thm 1), deciding P1∩P2 ≠ Q for V-polytopes (Thm 5), for an H- and a
   V-polytope with Q given by facets (Thm 6) or vertices (Thm 8). The paper itself states that "the non-redundant
   H-representation of P1∩P2 can be computed via linear programming if P1, P2 are H-polytopes". No theorem concerns
   emptiness.
3. **Emptiness of polytope intersections is polynomial** [THM-src, standard LP theory; Khachiyan 1979 is cited by
   Tiwary]: for any finite family of H-polytopes it is one LP feasibility problem; for V- or mixed representations it
   is also an LP (convex-combination variables). Hence **Knoblauch's Example 1 is solvable in (weakly) polynomial time
   per task** by keeping all 2Σn_t constraints and solving one LP — an algorithm that has perfect memory (Thm 2) and
   is not NP-hard. The polytope branch of Thm 1 and the sentence in Peng et al. 2023 §2.1 ("verifying whether ∩G_t is
   empty or not is in general NP-hard even when every G_t is a 'simple' polytope (Tiwary, 2008)") are **[X]
   unsupported**.
4. **The tropical branch is valid but conditional** [THM-src]: Theobald Thm 3.1 — deciding nonemptiness of the
   intersection of m tropical hypersurfaces (dense encoding) is NP-complete, even with degree ≤ 2; Thm 3.2(i) — for a
   fixed number m it is polynomial. In Knoblauch's reduction the stream supplies m = T hypersurfaces one by one, so the
   *total* computation of an optimal CL algorithm is NP-hard **if** every (degree ≤ 2) tropical hypersurface can be
   a task's satisfying set. Knoblauch et al. give no model/criterion with that property (tropical hypersurfaces are
   measure-zero polyhedral complexes; the paper's only example produces polytopes), and the claim that neural-network
   SAT sets are "at least as hard to intersect as polytopes" is unproven.
5. **What survives** [E]: the perfect-memory theorem; NP-hardness for criterion classes rich enough to encode
   tropical prevarieties. Richer, non-convex SAT sets (e.g. unions of polytopes) may well encode NP-hard
   feasibility problems [HYP], but that would be a different argument from the one the paper makes. **What CAM may rely on**: exact feasibility/conflict checks
   against stored linear constraints or quadratic statistics are tractable (LP; C-ICLMATH-12's conflict statistic is
   closed-form); the cost of exactness is memory, not computation.

Proposed resolution lines for `kb/disagreements.md` are in `lit/SYNTH_KB_ENTRIES.md` (D-LITSYNTH-1, C-LITSYNTH-1/2).

### 4.3 ICL citation graph: coverage re-checked

The graph in [ICL] was built on 2026-12-08 from Semantic Scholar (50) ∪ OpenAlex (47). Re-check this session:
OpenAlex `cited_by_count` = 47 (index updated 2026-12-06), newest citer dated 2026-10-18, all already in [ICL §4];
an arXiv phrase search for "ideal continual learner" returns only the ICL paper itself; Semantic Scholar returned
HTTP 429. **No citer is missing as of 2026-12-08**, so [ICL §2-3] stands unchanged: no citer gives (a) exact ICL with
persistent plasticity for trainable deep networks, (b) sub-quadratic exact storage for many tasks, (c) rank-driven
expansion for nonlinear models (C-LITE-8).

---
## 5. The seven questions of DIRECTIVE Part 5 §9

Format per question: **answer**; strongest evidence **for** and **against** (scale, assumptions, how it was
verified); what is **untested**; how the lab's own Round-1 results bear on it (all [EMP-ours]/[THM-ours] are single
team unless REPRO-1/2 confirm them).

### Q1. Has anyone demonstrated exact or bounded behavioural retention without task labels?

**Answer.** Yes, but only in three narrow senses, none of which covers a jointly learned nonlinear network:
(i) **joint-training equivalence** of a linear readout on a {frozen} feature map, which is task-free by construction
but is *not* per-task behavioural retention; (ii) **exact locality**: outputs provably unchanged for inputs outside
an edit's deferral radius / outside owned slots, with the base network frozen; (iii) **regret bounds** for
piecewise-stationary sources with recurrence. Per-task behavioural retention for a task-free learner whose
representation keeps learning is not guaranteed anywhere, and Kim et al.'s theorem says it is bounded by task/OOD
inference quality. Grade: E for (i)-(ii) as constructions; S for (iii); U for task-free nonlinear guarantees.

| evidence for | scale | assumptions | verified |
|---|---|---|---|
| ACIL/G-ACIL/RanPAC/AFL: closed-form ridge head = joint ridge, single head, no task id | ImageNet-1k, d = 8,192 (ACIL); 7 CIL datasets (RanPAC) | {frozen}; λ fixed (RanPAC re-selects per task); retention ≠ joint equivalence (ACIL F = 2.75 %) | paper + code (`AnalyticLinear.py:100-128@0afd6bf`; `RanPAC.py:91-150@cf4b301`) [A §5.3] |
| OA online world model: dense FTL = joint ridge; no boundary to the model | 6 tasks × 100 episodes, 7 seeds; AP 72.93 vs perfect-memory deep model 73.09 | {frozen} random sparse features; {reward} given to planner; shared dynamics | full text; no agent code released (C-LITC-5, C-LITC-15) |
| GRACE: codebook substitutes values only within deferral radii; outputs elsewhere exactly unchanged | thousands of streaming edits, T5/BERT/GPT | base frozen; generalisation limited to radii | abstract + D §3.4 |
| MEMOIR / HoReN / MemSFT: frozen base + sparse-masked residual memory / growing Hopfield codebook / routed domain memory | thousands of edits / 50K ZsRE edits / Qwen3-8B…235B | isolation; retrieval by activation pattern, angular similarity, learned router | abstract [SYNTH] |
| Forget-me-not process: log-loss regret for piecewise-stationary, recurring sources; reuses stored segment models, no labels | simulated sequence prediction | one model per regime; small scale | abstract + proceedings metadata [SYNTH] |
| PMF-CL: exact Pareto-minimal forgetting formula for quadratic losses; bound for QUB losses; O(d²) memory independent of T | linear/NTK models | per-task partition {bnd}; quadratic or QUB loss | full text [ICL §5] |
| Sparse memory fine-tuning: boundary-free, 11 % held-out loss vs 89 % full FT | 1.3B, 1M slots, 1000 facts | frozen model except top-t slot values, SGD; no guarantee | full text [D §3.3]; partial replications abstract-only |
| LLM CPT replay matches retraining | 405M-10B | {arch}; no guarantee | full text [B §4] |

| evidence against | scale | verified |
|---|---|---|
| CIL = within-task prediction × task-id prediction; task-id prediction ≡ OOD detection (Kim et al. NeurIPS 2022) | theorem | THM-src [C §2.3] |
| Regularisers ≈ fine-tuning when context must be inferred (Split CIFAR-100 Class-IL EWC 8.24 vs ER 37.57 vs joint 49.78) | multiple benchmarks | EMP-src [B §5] |
| Label-free routers degrade: SupSup entropy inference with similar tasks; LMC below oracle on 30/100-task streams and README numbers use task id; L2P batch-majority prompt vote; active dendrites 76.9 % (inferred context) vs XdG 95.4 % {ID-test} on 100 permuted-MNIST tasks | ≤ 2,500 tasks, small nets | code + EMP-src (C-LITC-7/8, C-B-16) |
| Stability gap: transient forgetting after every switch, even for exact incremental joint training | standard CL benchmarks | EMP-src, one research group, two papers (C-B-12) |
| AlphaEdit's protected-key projection degrades by 5,000 edits in an independent reproduction | 4 LLMs, CounterFact | HTML [SYNTH] |

**Untested** [U]: a task-free learner with a *learned* encoder and a stated per-task retention bound; routing accuracy
measured per sample (batch size 1) for the "task-agnostic" methods whose code was read (L2P, LMC; D-LITC-2/3 — the
released numbers assume task-pure batches or task id). **Lab**: E-A1 and C-ICL-3 confirm (i) to tolerance; C-RETG-5 shows (i) ≠ retention; H2's slot memory gives
(ii) bitwise (C-H2-1) but generalises poorly (C-H2-7); X3 proves a retention invariant conditional on correct
mechanism identification, error ≤ old + P(misid)·L_max (C-X3-2) — the right *form* of a label-free bound, single team.

### Q2. Has anyone demonstrated continually learned nonlinear representations without destructive drift?

**Answer.** Not without an archive. With replay, LLM continual pre-training keeps a learned representation's old
competence at the level of retraining (empirical, single seeds, two scales). Without replay, the only exact result
protects the *stored/spanned* inputs of each layer, and the published numbers are multi-head {ID-test}. State-of-the-
art analytic and prompt methods avoid the question by freezing the encoder. Grade: E {arch} (empirical); E for
stored-input exactness (theorem) but X for "no forgetting" as usually read (D-B-2); U for archive-free retention of
a learned encoder's function on unseen old inputs.

- **For.** Ibrahim et al. (TMLR 2024) and Abbes et al. (CoLLAs 2025) [E {arch}]; Adam-NSCL/GPM lemma (exact on
  spanned inputs; GPM BWT = 0.00 on 20-task miniImageNet with task heads and test-time task id; GPM code uses
  test-batch BN statistics) [THM-src + CODE; B §2.3]; BI-R internal replay works only if non-replayed early layers
  barely change [B §3]; Delta N-gram / N-gram table writes: base representation drift plateaus after the first task
  while LoRA drift accumulates (26 %/15 % vs 64 %/35 % on math/code) [S; D §3.3]; Nestor (nested sparsity) forgets less
  in continual pre-training at growing scale [S, abstract; SYNTH]; width reduces forgetting at finite width (Lin et al.
  ICML 2023 theorem; Mirzadeh et al. 2022) [E; A §3.3].
- **Against.** SDM-MLP fails when its encoder is trained jointly and needs a fixed embedding (Bricken et al. ICLR
  2023) [S, PR]; representation drift breaks feature-keyed episodic indices (Káli & Dayan) [PR]; deeper layers carry
  most forgetting (Ramasesh et al.) [EMP-src]; superposed features re-arrange in discrete jumps (Elhage et al.)
  [EMP-src]; LoRA "learns less and forgets less" — retention by reduced plasticity (Biderman et al. TMLR) [PR];
  anterograde-interference phase (Shan et al.) [THM-src]; continual representation learning loses plasticity (Dohare
  et al. Nature 2024) [E]. Stored statistics cannot backfill new nonlinear features (C-ICLMATH-11) [THM-ours].
- **Lab.** ICL-MATH E2: exact protection on stored samples, 192/200 runs raise held-out old-task error; H3 worst-task
  −13 to −35 points with exact probes (DIRECTIVE §5.2); hard ICL on a fixed nonlinear encoder interpolates
  approximation error (C-ICL-13). These agree with the literature: exact protection of samples is not protection of a
  representation's function.

### Q3. Has anyone demonstrated generalisation across genuinely novel task combinations?

**Answer.** Yes, for unseen *combinations of known components* when the compositional structure (which component
applies to which factor) is supplied or matched by construction; not for structure that must be discovered, and not
for genuinely new components. Grade: E {struct} (theory + independent empirical lines, including the lab's);
S for label-free modular routing (LMC OOD composition, {bnd}); U at scale without structure.

- **For.** First-principles theory: compositional generalisation follows from training support plus an architecture
  matching the generator's composition (Wiedemer et al. NeurIPS 2023) [S, abstract]; Mendez & Eaton line: separating
  assimilation from accommodation gives forward transfer with per-task structure {bnd}{struct} [C §2.4]; LMC: OOD
  generalisation by composing modules and merging independently trained modular nets without fine-tuning, task-
  agnostic at test in the LMC(A) variant {bnd} [S; C-LITC-8]; CDL: per-variable dynamics with tested parents generalise
  to unseen states [S]; successor features + GPI: never worse than the best stored policy for rewards linear in
  features [THM-src; C §2.7].
- **Against.** SCAN: seq2seq networks fail systematic composition (Lake & Baroni ICML 2018); standard nets do not
  reuse submodules (Csordás et al. ICLR 2021); learned modular architectures are sub-optimal at discovering known
  modular structure (Mittal et al. NeurIPS 2022) [S each; SYNTH].
- **Lab** {struct}: a factored mechanism library routed by observed mechanism codes reaches R² 0.854 on held-out
  variants where monolithic RFF-FTL / Losse-FTL / MLP+replay score −0.19 / −0.96 / 0.43 (C-IMPLW-3); X3's versioned
  library predicts never-visited combinations as well as visited ones (NMSE 0.028 vs 0.025) and plans zero-shot at
  0.93 of oracle return on unseen objective × unseen combination tasks (C-X3-9, C-X3-13); H2's slot memory fails
  compositionally (0.21 vs 0.83 analytic; DIRECTIVE §5.4); a context × feature product encoder makes hard ICL work on
  unseen combinations (C-ICL-13). All of these give the learner the factorisation or codes in part (DIRECTIVE §5.6).

### Q4. Has anyone demonstrated sublinear growth in structured environments?

**Answer.** Yes, when the structure is given or the environment recurs over a finite set of mechanisms; learned growth
triggers give constant-factor or sub-linear savings but test input novelty, not "which mechanism changed". Without
structure, growth linear in the novel information is unavoidable (Chen et al.; Fano-type counting C-X2-12,
C-THEORY-11). Grade: E {struct} / {ID-test}; S for learned triggers; U for mechanism-indexed growth from raw streams.

- **For.** CSP: no forgetting and growth sub-linear in tasks over 18 Brax/Continual World scenarios, α supplied at
  test {ID-test} [S; C §2.1]; MNTDP {ID-test}; Mendez et al. 2022: bounded by graph nodes {struct}; Li et al. ICLR
  2025: experts specialise to N recurring linear models, gate frozen after O(M) rounds [THM-src]; CN-DPM, Nagabandi
  CRP, LLIRL, Jerfel DP mixture: growth per discovered mode [S]; IBP priors (H-IBP; weight-factor dictionary) grow
  with task complexity and reuse factors [S, abstract; SYNTH]; KRLS ALD: dictionary ≤ Cν^{-d} [THM-src]; MDL library
  learning keeps old abstractions and grows by compression gain (DreamCoder, Stitch, LILO) [PR; D §4].
- **Against / limits.** Single-pass lower bound Ω(kdb/ε) [THM-src]; LMC spawns fewer modules than the oracle but loses
  accuracy on 30/100-task streams [S]; every learned trigger reviewed (LMC z-score, CoPE probes, DEN loss, CN-DPM
  likelihood) is an input-novelty test [C §2.2].
- **Lab.** ICL width equals intrinsic rank independent of T = 1000 on compatible linear streams (C-ICL-8);
  function-novelty allocation gives modules = distinct (variable, mechanism) pairs, r = 0.998 {struct: factorisation
  known} (C-IMPLW-4); X3 ends with 23.3 modules (true 18) vs 83.3 for a task-level mixture, exactly 18/18 when well
  specified, but versions explode under a hidden parent and change-point errors bias towards growth (C-X3-10/11/12/15);
  H2 locked slots grow ×1.36-1.46 for 20× more recurring experience (C-H2-8).

### Q5. Has anyone demonstrated persistent neural learning across independent sessions?

**Answer.** For any method that writes into weights (L3/L4), persistence across a process restart is trivial — the
weights are checkpointed — and nobody reports the stronger DIRECTIVE §16 protocol (fresh process, episodic retrieval
disabled, cumulative improvement over a frozen baseline across many sessions). The methods marketed as "learning at
test time" do not persist by design. The LLM studies of sequential parametric writes show that persistence of
*content* decays quickly without a protection mechanism and depends on the data of later writes. Grade: E for the
reset of TTT/fast-weight state; S for sequential-write decay at LLM scale; U for the restart protocol.

- **For.** Sparse memory fine-tuning, null-space and normalised editors and codebook editors write into persistent
  parameters: 1000 facts (SMF, 1.3B) [S]; 2,000 edits stable in AlphaEdit and its reproduction [E]; 10,000 edits with
  norm constraint + early stopping (Gupta et al. 2025, EMNLP Findings per OpenAlex) [S]; 50K (HoReN, codebook) [S];
  "up to 2M edits while maintaining high accuracy" (UltraEdit, TMLR 2026, lifelong normalisation; StableEdit ICML
  2026 proves LN + ridge gives asymptotically orthogonal, norm-bounded updates) [S, abstract; SYNTH]. SEAL persists
  each self-edit by merging its LoRA into the base (`continual_self_edits.py:158-170,294@6d9c9f9`) [CODE; D §3.1].
- **Against.** Titans/ATLAS/Miras/TTT/TTT-E2E/In-Place TTT reset the written state per sequence and freeze slow
  weights [E: papers + code]; Nested Learning does not specify whether the slowest CMS level persists across documents
  and has no official code (D-LITD-1, Q-LITD-6, unchanged after this session's citer search) [E for absence];
  SEAL's accuracy on earlier passages "gradually declines as the number of edits increases" [S]; after 20 sequential
  writes + merges into Qwen3, recall of earlier facts is 1 % with repeated-statement writes vs 46 % with 24 varied
  restatements, and retention depends on later writes' data regardless of method (O'Neill et al. 2026) [S, abstract;
  SYNTH]; in CL-Bench, dedicated memory systems do not beat naive in-context learning at improving with experience
  (non-parametric systems; abstract) [S; D].
- **Lab.** X3's learned state survives a restart bit-exactly (C-X3-14); RET-G showed that re-solving from statistics
  in a new process changes bits with the thread count, so frozen analytic modules must persist W, not only (A, B)
  (C-RETG-11). AUDIT-1 found CAM Live's learned weights had no decision authority (DIRECTIVE §6): persistence of
  parameters is not persistence of *learning that matters*.

### Q6. Has anyone demonstrated exact protection without loss of plasticity?

**Answer.** Not in fixed capacity, and it cannot be done there: every exact protection mechanism consumes the
dimension it protects, and theory exhibits a regime of zero forgetting with failing new-task generalisation. With
growth, exact protection plus full plasticity on new capacity is achieved by isolation (new columns, masks, codebook
entries, sealed slot banks, new mechanism versions), at growth per task/item and with retention moved into the
router. Grade: E for the fixed-capacity impossibility (counting + theorems + measured saturation at toy and LLM
scale); E for isolation-with-growth as a construction ({ID-test} or input-similarity routing); U for exact + plastic
with growth that tracks novel information rather than tasks.

- **Against (fixed capacity).** Each exactly protected linear site absorbs at most its input width (Math-of-CL Thm 6
  caveat; ICL L3) [THM-src]; Shan et al.'s anterograde-interference phase [THM-src]; GPM raises its energy threshold
  per task and OWM performance tracks projector-rank depletion [EMP-src]; AlphaEdit's independent reproduction
  degrades by ~5,000 edits on four models (saturation proposed, not measured) [S; SYNTH]; the remedy literature
  relaxes exactness (AdNS approximate null space, SGP attenuation, TRGP/CUBER selective reuse) [S/PR]; LoRA's
  learn-less/forget-less frontier [PR]; plasticity remedies re-initialise, which is incompatible with protection
  unless restricted to declared renewable capacity [E; C §2.6]; API (CVPR 2023) explicitly evaluates plasticity
  before each task and improves it "if necessary" — mechanism not verified here [S, abstract].
- **For (with growth / isolation).** PNN (exact old columns, fresh plastic column, quadratic lateral growth,
  {ID-test}); SupSup (fixed random backbone, one mask per task; exact retention, linear mask growth, entropy routing);
  CSP (anchor added only if it improves; {ID-test}); GRACE/HoReN codebooks; CompoNet; plasticity injection
  (function-preserving insertion) [PR/EMP-src; C §2.1, D §4]. Growth is not automatically plastic: inserted units are
  "backward-starved" in trained convolutional/residual nets (Lillo & Cheney 2026) [S, abstract; SYNTH].
- **Lab.** H3: exact layer-wise protection capacity ≈ width+1 facts per 128-wide site, ≈ 0.35 × width at 512, while a
  parameter-free LSH-routed mixture of protected experts learned 720-820 facts at similar parameter count (C-H3-3);
  plasticity-retention duality — new inputs resembling old ones cannot be learned, with > 60 % of the null space still
  free (C-H3-4); hard ICL stops learning after ~d/rank-per-task noisy tasks (C-ICL-9, C-ICL-14: "never forgets because
  it never learns"). These quantify the literature's qualitative statements and point to routing/sparsity (not
  dimension alone) as the lever.

### Q7. Has anyone demonstrated scalable mechanism discovery rather than mechanism-specific memorisation?

**Answer.** No. Label-free discovery of reusable mechanisms is shown only at small scale with the number of mechanisms
fixed a priori (competing experts, RIMs, NPS, modular networks), with factored state given (CDL), or in symbolic
domains with executable verification (DreamCoder/Stitch/LILO). Dictionary learning discovers features at very large
scale (SAEs, 34M features) but those are not causal mechanisms and are not learned continually. Audits of learned
modularity are negative. Every learned growth trigger tests input novelty rather than mechanism change. Grade: S for
small-scale discovery; E (jointly) for "modularity is not discovered for free"; U at scale.

- **For.** Parascandolo et al. ICML 2018 (experts specialise to independent inverse mechanisms on transformed MNIST/
  Omniglot without labels) [S]; RIMs ICLR 2021; NPS NeurIPS 2021; Kirsch et al. NeurIPS 2018 (modules specialise in
  interpretable contexts) [S]; CDL ICML 2022 (CMI-tested parents) [S]; Bengio et al. ICLR 2020 / Perry et al. NeurIPS
  2022 (adaptation speed / sparse-shift counting identify the factorisation, few variables) [S, THM-src for the
  bivariate case]; DreamCoder PLDI 2021 (rediscovers functional-programming and physics concepts; MDL library)
  [PR]; VASE NeurIPS 2018 (MDL-driven latent allocation with cross-domain latent sharing) [S, abstract];
  SAEs (Templeton et al. 34M features; Gao et al. 16M) [EMP-src; E §4].
- **Against.** Mittal et al. 2022, Csordás et al. 2021, Rosenbaum et al. 2019 [S each; SYNTH]; LMC's local routing
  degrades with many modules [S]; Li et al.'s convergent MoE needs a finite recurring set and a frozen gate [THM-src];
  growth triggers are novelty tests (LMC, CoPE, DEN, CN-DPM) [C §2.2]; Elhage et al.'s abrupt feature re-arrangement
  [EMP-src].
- **Lab.** X3 allocates exactly one version per mechanism when the world is drawn from its own model class (C-X3-11)
  but explodes under a hidden parent (C-X3-15); IMPL-W: observational data with a hidden confounder does not identify
  parents (edge AUROC 0.71-0.74, no gain from n = 500 to 8,000) while randomised interventions do (C-IMPLW-5) — i.e.
  mechanism discovery needs interventions or structural assumptions, which agrees with the causal-representation
  literature [C §2.8].

---
## 6. Disagreements: reconciliation

Status vocabulary: **settled** (decided by a source read this session or by code); **reconciled** (both positions are
true under different definitions/regimes, stated); **open** (needs an experiment; owner suggested).

| id | positions | resolution | status |
|---|---|---|---|
| D-A-1, D-ICLMATH-3 | Knoblauch et al. 2020 / Peng et al. 2023 §2.1: deciding emptiness of polytope intersections is NP-hard (Tiwary 2008) vs LIT-A / ICL-MATH: it is LP feasibility | Tiwary 2008's theorems are representation-verification problems; emptiness for H-, V- or mixed polytopes is an LP; Knoblauch's Example 1 is polynomial per task with perfect memory. Tropical branch valid (Theobald Thm 3.1, m in the input; polynomial for fixed m, Thm 3.2(i)) but its premise is not exhibited. Perfect-memory theorem unaffected (§4.2) | **settled** (LIT-A/ICL-MATH position confirmed; the tropical check LIT-A left open is now done) |
| D-A-2 | DS-AL "phase-invariant" vs LIT-A: only the main stream is proven | code + equations show the compensation targets depend on the phase-k main stream; nothing fetched this session changes it | **open**: 30-min experiment varying phase count on fixed features (owner: EVAL-HARDEN or REPRO-1) |
| D-B-1 | EWC per-task penalties "empirically valid" vs Huszár single recursive penalty | theoretical point stands [THM-src]; empirical size unmeasured | **reconciled** (theory) / open (size); low priority — the family is a baseline only (§3 M3) |
| D-B-2 | GPM "completely avoids forgetting (BWT = 0.00)" vs Task-IL {ID-test}, thresholded bases, transductive BN | code facts (C-B-7); the claim is true in its own protocol and is an oracle-routing number in DIRECTIVE §7 terms | **settled** as a fact about protocol; a single-head rerun is optional |
| D-B-3 | Adam-NSCL lemma vs official code (scaled projector, per-batch-mean covariance, BN drift) | code fact (C-B-8); effect on reported BWT unknown | **settled** (fact) / open (effect) |
| D-B-4 | O-LoRA orthogonal subspaces vs no input-space guarantee | soft L1 penalty in code; adapter-subspace orthogonality ≠ old-input invariance (the latter needs ΔW X_old = 0) | **settled** |
| D-B-5 | projection vs replay as alternatives vs complementary (Hess et al.: no consistent benefit of the combination) | no new evidence; the AlphaEdit reproduction shows projection alone is bounded at scale | **open**; testable in Round 3 hybrids |
| D-LITC-1 | OA: non-forgetting "by construction … under mild assumptions" vs LIT-C: A1 excludes first visits to new regions; sparse update is block-coordinate | IMPL-W reproduced the dense equivalence exactly and the empirical non-forgetting at CPU scale (C-IMPLW-7), and found the deep-model gap appears only under visitation shift (C-IMPLW-9); D-IMPLW-1 adds that FTL cannot revise changed mechanisms. Both statements hold: exact relative to joint ridge on fixed features (dense), empirical otherwise; the regret theorem does not certify non-forgetting | **reconciled**; the sparse-vs-dense lag (Q-LITC-1) is still unmeasured |
| D-LITC-2, D-LITC-3 | LMC / L2P "task-agnostic" vs code using task id at test / task-pure batches | code facts (C-LITC-7/8) | **settled** as code facts; per-sample re-evaluation remains the only fair number (owner: BENCH) |
| D-LITD-1 | Nested Learning: forgotten knowledge "circles back" from slower levels vs informal, in-context only, authors moved to sleep/replay | this session: 60 OpenAlex citers (to 2026-12-03) contain no cross-context/restart evaluation; no official code; the authors' 2026 paper consolidates by distillation + RL rehearsal into a larger network | **open**, LIT-SYNTH position: untested (U); needs the no-reset / restart ablation (Q-LITD-1) |
| D-LITD-2 | SDFT accumulates skills without regression vs degrades stable facts and resists revision (Harrington et al.) | regime-dependent, not contradictory: demonstration-conditioned skills vs discrete revisable facts; O'Neill et al. 2026 adds that retention of earlier writes depends on the data of later writes (varied restatements 46 % vs repeated 1 % after 20 writes) | **reconciled** (regime variable: write-data diversity and target type) |
| D-LITD-3 | TTT as test-time memorisation vs learned linear attention | irrelevant to persistence: the state is reset either way | **reconciled** for CAM purposes |
| D-LITD-4 | awesome-list venues vs arXiv records | arXiv/Crossref used | **settled** |
| D-LITE-1 | high dimension = exponential memory vs linear bits per parameter | different quantities (states vs bits) [E §0] | **reconciled** (LIT-E) |
| D-LITE-2 | sparse memory updates "enable CL with less forgetting" vs "sparse access gives no structural protection" | both true at different levels: sparse access reduces interference (SMF 11 % vs 89 %; MEMOIR; Delta N-gram) but the released code protects nothing (C-LITE-6); exact invariance needs frozen addressing + readout, ownership masks, no decay/momentum on owned rows — **demonstrated bitwise in the lab's H2 PSM** (0/895,063 failures, C-H2-1) at toy scale, where it costs generalisation (C-H2-7) | **reconciled**; the LLM-scale version (exactly protected SMF) remains untested |
| D-H2-1 (truncated in kb) | "sparse value-only updates give low forgetting" (Lin et al.) vs H2: without write masking, value-only updates still forget once footprints overlap (value-only SGD R² ≈ 0.6 vs exact sparse writes ≈ 0.75 on random facts) | same reconciliation as D-LITE-2 (different regimes: pretrained LM + TF-IDF selection vs synthetic overlapping footprints). `kb/disagreements.md` lines 42-43 lost their continuation lines (D-H2-1, D-H2-2); full text is in `proposals/H2/PROPOSAL.md:792-798` | reconciled; **coordinator action**: restore the two truncated KB lines |

Related lab disagreements touched by the literature (not re-decided here): D-THEORY-1 / D-RETG-1 (exactness of
projections is tolerance-level in IEEE arithmetic except for support-disjoint updates) — consistent with the AlphaEdit
reproduction's architecture-dependence and with C-H3-5 (bitwise only for axis-aligned slot protection); D-X3-1
(joint-equivalence vs per-latent-cause target) — the literature sides with versioning under conflict (PMF-CL's "zero
forgetting is impossible for conflicting tasks"; OWL's interference result; Kessler's Continual-Dreamer interference).

---

## 7. Ledger: established, single-source, untested

### 7.1 Established (E)

1. Exact joint-ridge equivalence of RLS/analytic heads on a frozen map; order invariance; mergeability [THM-src;
   lab E-A1, C-ICL-3].
2. Joint equivalence ≠ per-task retention under shared capacity [EMP-src ACIL; THM-ours/EMP-ours C-RETG-5].
3. Layer-wise null-space projection of the realised displacement preserves stored/spanned inputs exactly, nothing
   off them, and saturates at input width [THM-src; THM-ours C-ICLMATH-4/5, C-H3-1/3].
4. Raw-gradient projection before Adam/momentum breaks the constraint; several reference implementations do this
   [CODE; EMP-ours C-H3-2].
5. Regularisation ≈ fine-tuning in Class-IL; replay is the frontier under compute budgets and at LLM scale {arch}.
6. Sequential local edits collapse; projection extends but does not remove the limit [2 studies + independent
   reproduction].
7. TTT/fast-weight states reset per sequence; slow weights frozen [papers + code].
8. Single-pass memory lower bound; exponential-family limit for bounded exact summaries; perfect memory of optimal CL.
9. Polytope NP-hardness of optimal CL is unsupported (X); tropical-branch hardness holds conditionally [THM-src].
10. Durable capacity ≈ 1-5 bits/parameter; dimension buys addressing [E §0].
11. Plasticity loss and its multiple causes; remedies move parameters toward initialisation.
12. Task-id prediction ≡ OOD detection bounds class-incremental learning.
13. Compositional generalisation and mechanism-tracking growth occur with given structure {struct}.

### 7.2 Single-source (S) — important, not yet replicated

OA's 6-task result (reproduced in mechanism by IMPL-W at CPU scale); the stability gap under exact joint training
(one group); sparse memory fine-tuning's 11 % (partial
replications abstract-only); Delta N-gram's hub-row effect; UltraEdit's 2M edits; HoReN's 50K; StableEdit's
orthogonality theorem; Forget-me-not's regret guarantee; CSP's sub-linear growth; Li et al.'s convergent MoE gate (read at abstract level); Wiedemer et al.'s compositional-generalisation conditions; VASE's MDL
allocation; every lab architecture result (X1-X3, H1-H3) until REPRO-1/2 report. (Shan et al.'s phase diagram is
graded E as a theorem read in the source; whether CAM-sized finite networks sit in the anterograde-interference phase
is untested, Q-A open question 6.)

### 7.3 Untested (U) — no evidence found

1. A task-free learner with a learned nonlinear encoder and a stated per-task retention bound.
2. Archive-free retention of a learned encoder's function on unseen old inputs.
3. The DIRECTIVE §16 restart protocol (fresh process, retrieval disabled, cumulative gain) for any method.
4. Cross-context/restart evaluation of Nested Learning CMS or any un-reset fast-weight memory (Q-LITD-1).
5. Exactly protected (frozen-addressing, owned-slot) memory layers at LLM scale (D-LITE-2 at scale).
6. Bounded-growth exact protection with sustained plasticity (growth indexed by novel rank/information).
7. Per-factor (per-mechanism) growth triggers on raw streams without given factorisation (Q-LITC-4).
8. Rank-driven expansion ("new knowledge = new parameters") for nonlinear models (ICL L8).
9. Sub-quadratic exact representation of the ICL feasible set for many tasks (ICL L5).
10. Protected and renewable experts in one network (C §2.5 HYP).
11. Saturation curves of AlphaEdit-style projection vs protected rank (Q-LITD-5; the reproduction offers saturation
    only as an untested explanation).

---

## 8. What this means for the next rounds (literature view only)

These are [HYP] readings of the literature for the Round-3 designers, not results.

1. Build on the three exact constructions, and say which one each component uses: **M1** for heads/world-model
   regressions on a versioned encoder (persist W, keep the archive for backfill); **M2** only for shared layers whose
   protected rank is small relative to width, with a saturation monitor and new-task held-out generalisation reported
   (Shan phase); **M5/M6** isolation with owned slots/versions where exact bitwise invariance is required.
2. Routing is the weakest link and the literature's best label-free tools are probabilistic: BOCPD run-length
   posteriors for change detection (MOCA), CRP/DP mixtures or a Forget-me-not-style model pool for recurrence, and
   outcome-feedback routing (OWL) for same-input/different-outcome regimes. Evaluate per sample, report routing
   accuracy, and bound retention by P(misidentification) (the X3 form).
3. Treat compositional/mechanism results as conditional on {struct} until a learner discovers the factorisation;
   interventions (IMPL-W C-IMPLW-5) are what the causal literature says is needed.
4. Every claim of persistence must pass the restart protocol and show decision influence (AUDIT-1).
5. Baselines the literature says must be beaten at matched storage/compute: uniform replay / retrain-on-archive
   (GDumb), RanPAC/FSA "adapt once + second-order statistics", tuned stable SGD, LayerNorm + weight decay for
   plasticity, MLP + reservoir replay world model (C-IMPLW-9).

## 9. Limits of this review

- Abstract-level only for: all new SYNTH records except the AlphaEdit reproduction (HTML), Knoblauch (full),
  Tiwary (full), Theobald (theorem statements); API (CVPR 2023) mechanism could not be verified (CVF PDF fonts not
  extractable; HTML returned 403).
- Semantic Scholar was rate-limited (HTTP 429); OpenAlex and the arXiv API were used for citer lists.
- No repository was cloned; one README was read (`kb/repos_SYNTH.jsonl`).
- Venue conflicts from LIT-MATRIX used here: Memory Layers at Scale = ICML 2025 (verified on PMLR); Cheung et al.
  superposition = NeurIPS 2019 and Ramsauer et al. = ICLR 2021 (OpenAlex locations); Gupta et al. 2025 = Findings of
  EMNLP 2025 (Crossref). The others in `kb/LIT_MATRIX_README.md` §3 are not cited with a disputed venue/year here.
- Details of the targeted searches, citer lists and what was fetched: `lit/SYNTH_GAPS.md`.
