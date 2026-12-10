# Failed ideas and negative results (cumulative; never delete an entry)

Format: `- [F-<id>] <idea> — what happened — what it taught — evidence`. Discovery-mode discards are added here by the
team that ran them, with the LOG.jsonl run ids.

## Carried over from Rounds 1-7 (sessions 1-3)

- [F-R-1] Exact protection of stored probe samples (null-space / GPM-style projection) as retention — exact on the probes,
  held-out old-task error still rises (192/200 runs, ICL-MATH E2; off-probe drift 0.15-0.84) — protecting samples is not
  protecting a function — theory/RETENTION_GUARANTEES.md, REPORT.md §5 Q3.
- [F-R-2] CRISP box certificates — protect input boxes, not capabilities; pool-vs-isolate rule unsolved — reviews/R4.
- [F-R-3] VCEN V1 versioned features — state grew to 3.5-29 MiB; E-B3 "wins" reversed against ridge at matched bytes —
  growth without a useful-growth criterion buys nothing — reviews/R6/REPORT.md.
- [F-R-4] REX commit gate — near coin flip; detector fires on task switches; crashes on E-B9 — reviews/R4, R5.
- [F-R-5] Exact backfill on a fixed feature map (E-B7) — equals joint retraining and still forgets 0.46-1.74 — the limit is
  capacity / representation, not the optimiser — REPORT.md §5 Q1.
- [F-R-6] Label-free mechanism learner without the public layout — E-B4 −0.321 (R5: −1.09) — the learner did not discover
  the slot structure itself — reviews/R5.
- [F-R-7] More confirmation rounds on E-B4 — +0.025 over a layout-given replay; matched by more replay steps, beaten by a
  cue-routed ridge — a confirmation campaign on a toy margin teaches little — reviews/R7/REPORT.md.
- [F-R-8] CAM-type neural parametric learning vs retrieval of the same verified experience — 0/30 Level-6 passes; the
  rehabilitated copy is not better than existing CAM — parametric learning must add something retrieval cannot —
  cam_rehab/INTEGRATION_REPORT.md.
- [F-R-9] Benchmarks whose memory budget never binds — at ≥ 1 MiB replay / kNN held the whole stream on every R5-R7
  family, so "forgetting" barely occurred — benchmarks must bind memory or require feature learning — C-R6-7.

## Session 3 (DNI wave 1)

- [F-J-1] CLE, SkillLearnBench, LifelongAgentBench as Tier-4 benchmarks — rejected: Docker required, missing licences,
  frontier solver / judge dependence, no held-out split separating memorisation from generalisation, SkillLearnBench
  evaluates on its seed instance — published agent-learning benchmarks target frontier models and context learners;
  the lab must build the contextual / parametric separation itself — dni/teams/J/BENCHMARK_AUDIT.md.
- [F-J-2] (prior art, not our run) Weight training from outcome-only serving feedback without an exploration budget —
  ServeLearnBench App. D.5: SFT / GRPO at 14-32B could not obtain successful trajectories — give verified retries or
  demonstrations a cost, and gate on parametric acquisition before comparing to memory — dni/teams/J/DEMO_DESIGN.md.
- [F-I1-1] Syntactic-only refactoring for library learning — misses reuse hidden by commuting / rewritten variants —
  refactor modulo behavioural equivalence — dni/teams/I1/FAILED.md.
- [F-I1-2] Cache prior mass proportional to the number of stored items — dilutes the base grammar, solve rate drops —
  prior mass must track observed reuse (H-I1-2) — dni/teams/I1/FAILED.md.
- [F-I1-3] "Freeze every solution as a macro" (OOPS-style) — strong under exact repetition, below the frozen model under
  nuisance (0.51 vs 0.90 L1) and on unstructured streams (0.33 vs 0.92) — storing everything is not compounding —
  LOG 8b409146e893.
- [F-A-1] One-class protected regions (density / PPCA / feature-Mahalanobis) for label-free growth — contain 64-98 % of
  an overlapping new regime's inputs; rotation acquisition 0.30 vs 0.87 — protection must be fitted against the
  alternative, which needs memory — LOG 90c335ec3345.
- [F-A-2] A constant per-growth conformal level — leakage adds up over growth events (forgetting 0.017 vs 0.002 with a
  summable schedule) — LOG c2875b1b8c12.
- [F-A-3] Read-only first-layer laterals as the reuse mechanism — no forward transfer (0.553 vs 0.562) — LOG
  d5cb0a2e5608, e499ef604ae1.
- [F-A-4] A certified gate on class-incremental CIFAR from scratch — the gate never opens (acquisition 0.042); even all
  old data certifies only 17-29 % of new-class images at α = 0.01 — label-free certified isolation fails where new and
  old inputs overlap (Prop. 3: ≥ 1 − α − TV) — LOG dcd38e9bdb02.
- [F-A-5] Immediate-gain growth trigger under a plastic replay trunk — never fires; forgetting arrives later (0.055) —
  trigger growth on measured interference — LOG a15f2b9f5e0e.
- [F-RD-1] Statistics-only learned metric (within-class whitening on a frozen random CNN dictionary) — saturates after
  ~10 classes; no compounding — inside the exact archive-free class only the prior can be learned (RD-2) — LOG
  794087e88fc6, 5466da9f6b79.
- [F-RD-2] Zero-padding new feature families into old statistics — final 0.10 vs 0.34 archive-free transported head /
  0.44 oracle — dni/teams/RD/FAILED.md.
- [F-RD-3] Frozen stem + latent archive (E4) — 0.317-0.335 final, held-out probe 0.556 vs replay 0.642 (not yet logged)
  — dni/teams/RD/FAILED.md.
- [F-K-1] LIBRA's MDL abstraction as the source of compounding (critic K-I1) — a cache of the learner's own solved
  programs explains ~89 % of the depth-3 gap (cache-only 0.71 vs 0.78); a third of depth-3 solutions are one stored
  token — skill caching is not abstraction; compare against a pure skill-library baseline at matched TOTAL compute —
  dni/teams/K/I1/CRITIQUE.md.
- [F-RD-4] Frozen feature families as feature learning (H-B1) — equal-size random families recover ~78 % of the
  held-out probe rise (0.609 vs 0.639-0.648) — dimension growth is not representation learning; always run the
  equal-size random control — LOG 67b9c9475993.
- [F-K-2] CRG-D conformal region-gated growth as an architecture (critic K-A, coordinator-reproduced) — on separable
  streams the certificate is unused (a nearest-mean-image router already routes 99.99 %); on overlapping regimes it is
  harmful (router + fresh columns 0.759 vs CRG-D 0.675 on mix-50); dense + replay 0.866 beats both — label-free
  isolation needs a router at least as strong as the trivial one, and loses to shared training where regimes are
  compatible — dni/teams/K/A/CRITIQUE.md.
- [F-K-3] Archive-free feature learning on Split CIFAR from scratch (RD's transported head, immutable learned families) —
  every variant (0.270-0.344) loses to NOT learning features: random features declared at t = 0 + exact cumulative head
  0.4035 (critic K-RD; RD's own iff-rand 'oracle', mislabelled) — the killer baseline for any Tier-1 feature-learning
  claim is an equal-width random-feature exact head; an 'oracle' label can hide the strongest baseline — dni/teams/K/RD/CRITIQUE.md.
- [F-I2-1] CRL fixes for hidden intermediates and plasticity — coalition helper funding +0.004, two-part parent prior
  −0.022, strict admission neutral, re-entry without new information zero upgrades — a helper cannot be paid for while
  its parents are imperfect; fix the error cascade first — dni/teams/I2/FAILED.md.
- [F-D-1] Soft (gradient-learned) module structure over a shared library, joint i.i.d. training (Mendez & Eaton
  soft-ordering style, same radius-1 modules and interface as EGL) — on T2-TAPE calib it does not even acquire the
  trained depth-2 tasks (≈ 0) and scores ≈ 0 on every held-out group — continuous relaxations do not become the
  generating discrete structure even when the module class is exactly right (synthesis failure causes F3/F4) — Team
  D LOG runs `soft_modular_joint`.
- [F-D-2] Monolithic translation-equivariant conv nets with context FiLM (joint i.i.d., replay, fresh) on
  T2-TAPE — acquisition of trained depth-2/3 tasks ≈ 0 at 96 tapes per task; held-out ≈ 0 with embedding-only or full
  fine-tune adaptation — the data budget that suffices for composition is far below what end-to-end learning of the
  composites needs — Team D LOG runs `conv_*`, `mlp_joint`.
- [F-D-4] Per-task absolute acceptance thresholds for new mechanisms (EGL v0) — fail under 5 % target noise
  (held-out h3 0.20), at 32 tapes per task (no module ever accepted) and at V = 8 with 96 tapes (0/11 primitives) — a
  single task's evidence must pay a module's description length; acceptance must pool evidence across tasks and model
  noise — Team D LOG runs (noisy, lowdata, big96); FAILED.md D-F4/D-F6/D-F9.
- [F-D-5] Radius-2 (looser capacity bound) modules — not learnable from one task (held-out 0.56 vs 0.996) — the
  capacity bound is what makes a mechanism learnable from one task's data — FAILED.md D-F7.
- [F-D-3] Growth hypotheses that place a NEW module before a frozen suffix, fitted by gradient through the frozen
  suffix — almost never reach the acceptance bar; only deferral (retry once the primitive is seen in a prefix + new
  context) rescues these tasks — Team D FAILED.md D-F3.
- [F-E-1] "Beats kNN over the same store" as evidence of intelligence beyond retrieval — item-matched gains of +0.10 to
  +0.45 shrink to ≈ 0 at matched persistent bytes, and exemplar-free exact learners in a fixed space beat every
  consolidated learner (CLIP SLDA 0.769; CIFAR random-2048 ridge 0.404 vs ≤ 0.353) — RQ-D comparators must include a
  store-only learner, a bytes-matched store, exact all-data statistics and a wide random dictionary with an exact head
  — dni/teams/E/FAILED.md FE-1.
- [F-E-2] Stream anchoring (SA-CLS) on top of CLS-ER — +0.002 to +0.016 — once a slow EMA exists, a memory-free anchor
  adds almost nothing — dni/teams/E/FAILED.md FE-2.
- [F-B-1] ES with σ = 0.1 on every meta-parameter of a learned optimizer — meta-validation fell 0.828 → 0.817 as the
  learning rate drifted down — ES smoothing bias: with large σ it optimises a perturbation-robust, smaller step. Use
  σ ≈ 0.02 on the network part and search the scalar knobs in rescaled units — dni/teams/B/runs/meta_es1.json.
- [F-B-2] A learned per-parameter consolidation operator (LCO, 45 meta-parameters) meta-trained on short permutation
  streams, as a transferable retention rule.
  - What happened: it rediscovered tuned EWC in family. Out of family it lost to the meta-train-tuned EWC / SI it had
    matched (−0.02 to −0.07). At 4× length it fell below fine-tune (plasticity collapse from a learned base step tuned
    to 3-5 tasks). It lost to equal-bytes replay everywhere (by 0.035-0.24).
  - What it taught: a learned rule transfers acquisition, not protection. Two hand hyperparameters transfer better
    than 45 meta-learned ones: EWC's meta-train-tuned values are the oracle values on rot10. Archive-free per-parameter
    operators are information-bound (PROPOSAL_B1 Remark B1-1). Family 4 should learn rules over memory.
  - Evidence: LOG b28c2ed0535c, 7abc52c9d440, 61fe325e4a6f, 937903a42cff.

### Proposed claim for `kb/` (literature, from SYNTHESIS.md)

- No published learned optimizer or meta-learned continual learner has been shown to transfer *retention* to a
  different stream family beyond 5 tasks.
  - The strongest case is ACL (Irie et al., TMLR 2025): Omniglot / Mini-ImageNet → Split-MNIST, 2-5 tasks, 72.2
    domain-incremental out of the box, below a 1.1k-image replay at 95.2.
  - ANML's learned neuromodulation is not causal: removing it gives 67.6 vs 67.0 (Frati et al. 2023); the head reset
    is what matters.
  - Corrections to the beaulieu2020anml and javed2019oml rows in `kb/papers_D.jsonl`: SYNTHESIS.md §5.
- [F-H-1] (LAB DATA ARTIFACT) mnist_shift rotation tasks as "overlapping regimes" — the shared stream's nearest-neighbour
  `_rotate` leaves an angle-specific pixel fingerprint: a 5°-apart pair has TV ≥ 0.95 (AUC 1.00) vs 0.41 (AUC 0.81)
  with anti-aliased rotation — every wave-1 "overlap" conclusion drawn from these rotations is really about weak gates
  (F-A-1, F-A-4, F-K-2 rotations, H-A4); coordinator added `rot_mode="smooth"` to dni/lab/streams.py (default kept
  for reproducibility) — LOG 8ddf0cd0eb70.
- [F-H-2] Archive-free linear transport of grown feature blocks (frozen CLIP base) — −0.15 (random) / −0.18 (learned)
  vs pre-declared random features or a latent archive at equal width; zero-padding 0.149 — the growth trilemma (H-T3)
  costs more than feature learning gains (+0.004 with complete statistics) — LOG 1e17c3afa276, 4b6df4f7edca.
- [F-H-3] Naive dependent re-binding after supersession in immutable libraries — child error 0 → 0.52; 10 % of
  dependents worse at K = 12 — version instead, validate pointer moves on fresh data — LOG e4f4c7fe2d81.
- [F-A-6] Interference-triggered isolation (ITG) — interference marks overlap, exactly where certified isolation fails;
  per-update bound 0.02 still accumulated 0.109 forgetting — LOG fa5783412c41.
- [F-A-7] A chain of past-certified one-sided gates (CRG / ITG / STG) — each gate is exactly 0 on old regions but
  arbitrary on future ones; later inputs were captured 29 % of the time — label-free routing needs a global
  comparison at test time, which gives up the exact-zero certificate — LOG 597d19959eec.
- [F-R8-1] Online feature learning on Split CIFAR-100 (E-B13, 20 x 5, one pass, batch 10, 0.16M CNN) vs NOT learning
  features: 8 random conv families (2,048-d) fixed at t = 0 + exact cumulative ridge head reach 0.348 / 0.351 (dev
  seeds 0 / 1; lam = n/1000: 0.358), above every online feature learner tried: ER 16 MiB with replay batch 50
  0.269 / 0.276, realistic 0.87M CNN + 10 % buffer 0.173, widened CNN (to 2.6M params) + ER 0.133, progressive
  columns 0.081 (+ replay 0.050), DER++ 0.105, GDumb 0.062, LwF / EWC / fine-tune 0.035 / 0.035 / 0.033. Only offline
  joint training is ahead (0.446). Confirms F-K-3 at 20 tasks. Its cost is state (33.6 MB float64 Gram at 2,048-d);
  at 9.5 MB the 720-d version (0.286) is still ahead of ER at 16 MiB. dni/teams/R8/CALIBRATION.md.
- [F-R8-2] On E-B14 (permuted MNIST, 1,000 tasks) no arm keeps both retention and plasticity: L2-init restores late
  acquisition to 0.93 of a fresh learner but has the lowest retention (0.116); random features + exact ridge retain
  best (0.211) but acquire at 0.25 of fresh; ER + continual backprop combine partially (0.65). Fine-tune with SGD
  momentum 0.9 collapses (0.40 of fresh late), with plain SGD it declines gradually (0.93): the regime must be fixed
  before registering.
- [F-H-4] Label-free versioned growth on class-incremental streams (Team H wave 2) — 15 archive-free selectors; best
  ties the single joint exact head only by using it as the selector (CLIP 0.7765 vs 0.7744; from scratch 0.391 vs
  0.393; smooth rotations 0.855 vs 0.8685) — versioned accuracy ≤ selector task-ID accuracy (Prop. W2-1); ~87 % of the
  oracle gap is task-IL vs class-IL difficulty; versioning pays only with legitimate context or separable tasks — LOG
  22fe7ffb2057, a0b7e0d255c2, bd32fd80b9d5.
- [F-K-4] Unknown primitives only first in trained programs (`newfirst`) — EGL, TableEGL and oracle-layout NMN all find
  only the shown primitives (h3 ≈ 0.17) — gradient through a frozen permutive suffix does not identify the primitive
  before it; an explicit inversion step is needed — dni/teams/K/D/CRITIQUE.md.
- [F-G-1] PolicyDesk-1k as designed, on CPU with readers ≤ 1.7B — no reader applies the policy even when it is in
  context (G1: 0.20-0.23 pooled), and the never-seen test forms can be solved by copying stored cases (G3: 0.44-0.51
  vs 0.19 blind) — a demonstration needs a reader that can use the knowledge AND test forms that do not decompose into
  stored cases; reasoning-first readers help (Qwen3-0.6B 14/20 vs 0/20) at ~124 CPU-s per item — LOG cf490cef8918,
  035c335a3d00, f6a1ae5de478.
- [F-G-2] Learning from solved records only (E-G1 ablation) — acquisition vanishes to blind level (N1 0.156 vs 0.089);
  the unsolved, partially labelled failures carry the learning signal (N1 0.53) — keep failed attempts as training
  signal — LOG e4d28cb2b448, 69ca5e467c83.
- [F-D-6] Self-training perception on the same data instead of retraining from the learner's own programs — 0.897 vs
  0.940 — the program-level explanation is the better teacher — dni/teams/D/PROGRESS.md.
- [F-D-7] Exact-preimage inversion for `newfirst` under perceptual noise — lifts token h3 0.17 → 0.74, but on MNIST
  renders h3 0.14 — inversion must be soft (over hidden tapes) — dni/teams/D/PROGRESS.md.
- [F-E-3] Continually learned features on top of random-2048 with an exact transported head on Split CIFAR-100 from
  pixels.
  - *What happened:* at matched bytes they do not beat a wider random dictionary: CAT-T 0.372 vs RF-3072 0.417. The
    best variant (with charge) is worth < 2× its bytes in random features.
  - *What it taught:*
    - Representation forgetting costs ≈ 0.09. Archive oracle 0.452 vs joint features 0.541.
    - Linear anchor transport costs 0.02-0.08 (R² ≈ 0.83).
    - Fixing transport alone cannot win. This is the decisive Tier-1 negative for RQ-B at this scale.

**FRONTIER.md**

- §1 (discovery): learned features beat byte-matched (and up to 6× larger) random dictionaries only on
  transform-multimodal streams (MNIST rotations, artifact-controlled). On natural-image class-incremental streams,
  random width + an exact head is the better use of bytes.
- §3: can representation forgetting be removed? For example, exact statistics at intermediate layers, or freezing
  consolidated ψ blocks with growth.
