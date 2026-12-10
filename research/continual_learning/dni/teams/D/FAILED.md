# Team D — failed / discarded ideas (what each taught). Run ids in dni/lab/LOG.jsonl.

- [D-F1] Monolithic conv with weak context conditioning (FiLM from a 0.1-scale embedding) — trained-task accuracy
  ≈ chance even on depth-1 tasks (seed 0: d1 0.002) — balanced permutive rules make the context-free average predictor
  exactly uniform, a symmetric saddle; conditioning must enter strongly (input bias + unit-scale embeddings) for the
  monolithic control to be fair. Fixed before any recorded run (dev seed 0, val split).
- [D-F2] EGL v0 explain threshold tau_e = 0.95 with modules fitted on 75 % of a task — correct depth-2 programs over
  0.96-accurate modules scored 0.87 and triggered a spurious module (library bloat, failure mode 2 of PROPOSAL_D1) —
  module errors compound along a program; fix = consolidation refit of an accepted module on all its task's tapes
  + tau_e 0.9. (Discovery-mode development on dev seed 0; not recorded as a run.)
- [D-F3] EGL growth hypotheses with the NEW module before a frozen suffix ("new + known") — gradient through a frozen
  permutive suffix almost never reaches the 0.9 acceptance bar within 400 steps (seed 0: 0/4 such tasks) — such tasks
  are only solved by DEFERRAL (stored, retried after the primitive is learned in a prefix + new context). A learner
  that needs "new-first" contexts would need an inversion step (EM over the hidden tape), not more gradient steps.
- [D-F4] EGL growth decided from ONE task's evidence (run 'T2-TAPE lowdata egl', LOG.jsonl) — with 32 tapes per task
  no module is ever accepted (held-out ~0.7 < 0.9) and EGL scores ~0 everywhere — a single task cannot pay a module's
  description length when it carries less information than the module; growth must pool evidence for the same
  unknown across several pending tasks (joint MDL over the pending store), which is also what DreamCoder's
  corpus-level compression does.
- [D-F5] Bounded deferral store without a curriculum (run 'T2-TAPE shuffled egl') — 512-tape store fills with tasks
  that are unexplainable while the library is empty; FIFO eviction drops the only contexts of latent primitives
  (seed 2: 4/8 primitives, h2 0.49; seed-mean h3 0.85 vs 0.98 with curriculum) — deferral needs memory proportional
  to the unexplained frontier, or an eviction rule that keeps evidence about distinct unknowns.
- [D-F6] Scaling the alphabet without scaling per-task data (preset big96: V 8, 96 tapes per task) — EGL d1 0.51,
  0/11 primitives — the same per-task-evidence limit as D-F4: a module's table grows as V^3, the evidence per task
  does not. The `big` preset was re-defined with 256 tapes per task; the general fix is pooled evidence (D-F4).
- [D-F7] Loosening the capacity bound to radius-2 modules (run 'T2-TAPE calib egl_r2') — 0 modules in 5/5 seeds.
  Direct check (seed 0, first task, 72 training tapes): a fully trained radius-1 module reaches held-out 0.996, a
  radius-2 module 0.56-0.58 after 400-1,500 steps (train 1.0). It memorises the two irrelevant outer positions — the
  capacity bound is what makes a mechanism learnable from ONE task; "absorption" of composites (F2) could not be
  tested at this data size.
- [D-F8] Prediction H-C1d ("without deferral the library bloats and hprim drops") — refuted (run 'T2-TAPE calib
  egl_nodefer_v2'): growth acceptance already requires held-out >= 0.9, so nothing spurious is ever forced; held-out
  groups are unchanged. Deferral's real value is backward transfer to trained tasks that arrived too early (d2 0.85 →
  0.99, late 0.82 → 0.98). Lesson: the acceptance test, not deferral, is what prevents bloat.
- [D-F9] Absolute acceptance thresholds (tau_e = tau_g = 0.9) under 5 % target noise (run 'T2-TAPE noisy egl') —
  depth-1 modules pass barely (0.90-0.95 held-out on noisy data), correct depth-2 programs then score 0.85-0.86 and are
  rejected, the deferral store overflows, 2-3/8 primitives found, held-out h3 0.20 — acceptance must be relative to
  the data's noise ceiling (MDL with an explicit error model, or a margin over the second-best explanation), as
  PROPOSAL_D1 failure mode 4 predicted.
- [D-F10] (wave 2) Frame alignment of a discovered perception module with an ABSOLUTE gain threshold (≥ 0.4 of one
  task's raw code length) — on MNIST seed 2 (perception 0.85) the correct relabelling never cleared the bar, the
  learner fell back to the identity frame and everything downstream was ≈ 0 (run 't2_eglp_pix_mnist_OLDALIGN.json').
  Replaced by a RELATIVE criterion: the best of the 720 relabellings must beat the runner-up by > 10 % of a task's
  raw code length. On seed 2 it aligns after the first composable task: 418 vs 50 bits. Same lesson as D-F9:
  decisions must be relative to the alternatives, not absolute.
- [D-F11] (wave 2) Perception from k-means alone (no task feedback; pixels PCA-50, best-permutation accuracy 0.76) —
  too noisy for EGL to align frames or accept modules: ≈ 0 everywhere. Task-feedback hard EM (0.93) is what makes
  the perceptual front end usable.
- [D-F12] (wave 2) Self-training a perception net on its own argmax labels, with the same schedule and memory as
  composition-feedback refinement (run 't2_eglp_pix_selftrain_mnist') — perception 0.901 vs 0.905 without any
  refinement and 0.942 with program feedback; seed 2 is not rescued (h2 0.12). Representation improvement came only
  from feedback routed through the composed library.
- [D-F13] (wave 2) Card prediction "h2, h3 >= 0.7 for learned-pixel EGL-P" — h3 reached 0.63 even with refinement.
  Perception at 0.94 caps depth-3 outputs at 0.94^7 ≈ 0.65. Only the CLIP front end (0.977) clears 0.7 (h3 0.84).
  Lesson: compositional depth multiplies perceptual error, so a perceptual front end needs ~0.99 to support depth 3.
- [D-F14] (wave 2) A single hard-EM run for perception discovery — extending the learned-pixel arm to seeds 3-4
  exposed EM local optima. Seed 4 converged to 0.767 (two digits merged), the frame never aligned and everything was
  ≈ 0. Seed 3 reached 0.862. Over 6 restarts on seed 4, the cross-validated code length of the buffered tasks tracks
  label accuracy monotonically: 9,034 bits ↔ 0.756, 4,738 bits ↔ 0.920. So restarts are now selected by MDL (6
  restarts, no labels), and every perception arm was re-run with this (tag `_v3`). The 3-seed single-restart records
  stay in LOG.jsonl as the earlier result; the partial seed-3/4 files are `*_SUPERSEDED.json`.
- [D-F15] (wave 2) Inversion through TWO known suffix modules by nested preimages (`egl1_inv2`) — the second
  preimage runs on a partially unknown tape (wildcards), the depth-first search branches V-fold at every unknown
  position, and one seed did not finish in 11 min. It was stopped and nothing was recorded. A joint search over both
  hidden tapes (or propagating constraint sets instead of tapes) is needed. As a result, late primitives that appear
  only as (q, a, b) stay unlearned on newfirst (hlate 0.197).
- [D-F16] (wave 2) Inversion growth (EGL v1.1) behind a perceptual front end on the critic's newfirst structure
  (MNIST render, CLIP front end, perception 0.977) — 4/8 primitives, h3 0.14, against 0.74 on clean tokens. The
  exact-preimage tables are built from noisy perceived windows and do not pass the code-length test. Inversion under
  noise needs soft preimages (posterior over hidden tapes), not exact DFS.
