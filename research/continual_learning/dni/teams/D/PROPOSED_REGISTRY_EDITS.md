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
