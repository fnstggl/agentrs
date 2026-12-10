# Team D — proposed edits to shared registries (for the coordinator to merge)

## dni/HYPOTHESES.md

Update **H-C1** status: `open` → `supported (discovery), conditional` — evidence: LOG.jsonl Team D runs (T2-TAPE
calib, dev seeds 0-4; see dni/teams/D/PROGRESS.md "Results"). Condition: the learner's module class matches the
generator's locality (radius-1 local rules on a declared tape geometry); fails when the geometry is hidden
(`scrambled`, see H-C2).

New rows:

| id | RQ | hypothesis (falsifiable) | decisive discovery test | status | owner | evidence |
|---|---|---|---|---|---|---|
| H-C1a | C | Discrete program search over FROZEN capacity-bounded modules + one-new-module growth + deferral discovers the generating primitives of T2-TAPE and solves held-out depth-2/3/4 programs from 8 shots (≥ 0.9) where memorisers, monolithic nets and soft learned modularity score ≤ 0.2 | T2-TAPE calib, dev seeds | supported (discovery) | D | Team D LOG runs |
| H-C1b | C | Gradient-learned (soft) structure over the SAME module class and interface does not discover the primitives (the discrete-search component, not the module class, is what matters) | soft_modular_joint vs egl on T2-TAPE calib | supported (discovery, 3 seeds) | D | Team D LOG runs |
| H-C1d | C | Without deferral the library bloats and primitives are lost | egl_nodefer_v2 | REFUTED (discovery): no bloat, held-out unchanged; deferral's value is backward transfer to early trained tasks (d2 0.85 → 0.99) | D | Team D LOG runs |
| H-C1c | C | Recurring sub-programs promoted to parameter-free macros extend compositional reach (depth d_max+1) at constant search width | h4macro before / after macro acquisition (`--curve`), egl vs egl_nomacro | supported (discovery) — by construction of the search budget; the value is reach per search cost, not new capability | D | Team D LOG runs |
| H-C2 | C | A learner can discover the interaction geometry (which input positions a mechanism reads) from the first depth-1 task, so that EGL-style discovery survives the `scrambled` preset | T2-TAPE scrambled: held-out groups vs calib | supported (discovery, 5 seeds; assumes SOME 1-D local order exists): eglg scrambled ≈ egl calib (h3 0.975), EGL v0 and ORACLE-LAYOUT without geometry ≈ 0 | D | Team D LOG runs (eglg scrambled) |
| H-C4 | C | Acceptance of explanations / new modules by MDL pooled over the pending tasks with an explicit error model (instead of per-task absolute thresholds) keeps EGL's discovery under 5 % target noise, 32 tapes per task and V = 8 | T2-TAPE noisy / lowdata / big: held-out groups and primitive alignment | open (thresholds 0.9 → 0.5 is a partial fix under noise, see LOG) | D | – |
| H-C3 | C | EGL-style explain-then-grow transfers to a learned perceptual interface: the first library entry is a perception module (MNIST digit → token distribution) discovered without digit labels | T2-TAPE mnist preset | open | D | – |

## dni/FAILED_IDEAS.md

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

## Wave 2 (2026-12-10, CPU 54; LOG.jsonl team D; cards in dni/teams/D/CARDS_W2.md)

**dni/HYPOTHESES.md updates.**

- **H-C4** → `supported (discovery, 5 seeds)`. EGL v1 changes three things relative to v0:
  - count-table modules with evidence refinement;
  - MDL decisions with a symmetric-noise model;
  - pooled growth.

  | preset | h2 | h3 | v0 | run |
  |---|---|---|---|---|
  | noisy | 0.997 | 0.996 | 0.35 / 0.20 | 207b16347ec6 |
  | lowdata | 0.906 | 0.875 | ≈ 0 | 923786b512b8 |
  | big96 | 0.998 | 0.995 | 0.10 / 0.02 | f5564891e837 |
  | big | 1.0 | 1.0 | 18.7 CPU-min | 0707d962a5cb (15 CPU-s per seed) |

  - No regression on calib.
  - Refinement is the key ingredient (no refinement, lowdata: h2 0.32).
  - On lowdata and big96, EGL v1 *without* layout beats the ORACLE-LAYOUT neural NMN (lowdata h2 0.906 vs 0.616):
    the neural oracle is not a ceiling when data is scarce.
- **H-C3** → `supported (discovery, 5 seeds, final v3 runs 766af14d92ef / 30105d0cc6af), partial`.
  - Learned-pixel perception with refinement: 0.940 on all 5 seeds, h2 0.725, h3 0.630.
  - CLIP front end: 0.978, h2 0.887, h3 0.848.
  - The first-pass 3-seed figures that follow used a single EM restart.
  - Perception is discovered without labels from task feedback: 0.905, or 0.942 with composition refinement, against
    a supervised-label ceiling of 0.944-0.947 for the same net and pool.
  - With refinement, held-out h2 is 0.726 and h3 0.627 (b1525718086f). Every end-to-end killer baseline, including
    frozen CLIP with perfect memory, is ≈ 0 on composites.
  - With equal feedback, frozen CLIP + linear head beats the learned pixel MLP: 0.977 vs 0.942; h2 0.874 and h3 0.839
    (c662793e434e). Equal-width random features come last (0.908).
  - The card's "h3 ≥ 0.7" holds only for the CLIP front end. The learned-pixel front end reaches 0.63.

New row:

| id | RQ | hypothesis | test | status | owner | evidence |
|---|---|---|---|---|---|---|
| H-C5 | C/B | A perceptual representation keeps improving from the learner's OWN compositional experience: tokens of stored inputs are re-inferred under each context's current program, and the perception net is retrained, beyond what self-training on the same data gives | T2-TAPE mnist: perception accuracy and held-out groups, refine vs selftrain vs none, for learned / CLIP / random features | supported (discovery, 5 seeds, v3): pixel MLP 0.940 vs 0.897 (self) vs 0.900 (none), h2 0.725 vs 0.489 vs 0.460, robust only with program feedback; the same refinement lifts CLIP 0.899 → 0.977 and RF 0.833 → 0.908 | D | b1525718086f, e982b401ac50, c662793e434e, 5eab0daa3687 |

**dni/FAILED_IDEAS.md.**
- [F-D-6] Absolute thresholds for structural decisions, again: the frame alignment of a discovered perception
  module, with a fixed gain bar, failed on 1/3 seeds and broke everything downstream. Every structural decision must be
  relative to its alternatives (D-F9, D-F10).
- [F-D-7] Clustering-only perception (k-means on pixels, on random features or on frozen CLIP) as a symbol interface,
  with no task feedback: ≈ 0 on every arm. A pretrained encoder's clusters are not symbols. Task feedback (hard EM
  against the rules) is required.
- [F-D-8] Self-training a perception net on its own labels as "continual representation learning": no gain over no
  refinement (0.901 vs 0.905) and no rescue of the weak seed. Only feedback through the composed library improved the
  representation.

## After the K-D critique (2026-12-10, 09:20-10:00 UTC)

**H-C1 / H-C1a / H-C1b.**
- Accept the critic's scope and reason (K-D CRITIQUE §7). On token tapes, EGL is enumerative search over count
  tables: TableEGL reproduces it, and EGL v1 *is* a count-table learner.
- The held-out score measures identification, and it is flat from k = 1 on clean tokens. On MNIST, k = 2 helps under
  perceptual noise: CLIP-refine seed 1, h3 0.676 → 0.797.
- H-C1b's cause is the zero-first-order-signal barrier, not the absence of discrete search.

New rows:

| id | RQ | hypothesis | test | status | owner | evidence |
|---|---|---|---|---|---|---|
| H-C6 | C | Exact preimage search through a known (permutive) suffix module lets explain-then-grow discover primitives that only ever appear BEFORE known steps (the critic's newfirst) | newfirst: primitives aligned, held-out vs EGL v1 | supported in part (discovery, 3 seeds): h3 0.166 → 0.743, hprim 0.016 → 0.558; single-module suffixes only; late (q, a, b)-only primitives still missed | D | 3f51503d6749, 8c028614efdb |
| H-C3 (answer to the critic's decisive question) | C | On the MNIST render, a LEARNED perception module + the table library beats symbolic search over clustered features | symbolic nearest-class-mean front end (pixels / CLIP, same EM and refinement) vs trained head | supported (discovery, 3-5 seeds): symbolic ≈ 0 (never aligns), trained heads h3 0.630 (pixel MLP) / 0.848 (linear head on CLIP) | D | 79fdbca9f067, 04a49647245d, 766af14d92ef, 30105d0cc6af |

**dni/FAILED_IDEAS.md.**
- [F-D-9] Symbolic perception (k-means + hard EM + nearest class mean, in pixel or CLIP space, with composition
  refinement) as the interface of a table library on perceptual tokens: never aligns, ≈ 0. The perceptual readout has
  to be a trained (neural) module.
