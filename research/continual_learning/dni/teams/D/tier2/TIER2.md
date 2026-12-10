# Tier 2 — T2-TAPE v1: discovering and composing unknown nonlinear mechanisms without a layout

Owner: Team D. Status: discovery-mode benchmark (dev seeds 0-9 public). Generator `t2tape.py`, harness
`harness.py`, controls `controls.py`. Calibration numbers: §5 (filled from `dni/lab/LOG.jsonl` runs, Team D).

## 1. What it is, and why (lessons from E-B4 / E-B9)

**What the earlier benchmarks got wrong.**

| Weakness of E-B4 / E-B9 (R5, R7) | T2-TAPE |
|---|---|
| The learner was given the slot layout (`x_layout`) or mechanism codes. The mechanism arm went from 0.928 with the layout to −0.321 without it. | The learner sees only an opaque context code and (x, y). Programs, depth, primitive count and primitive identities are never given. The oracle layout exists only as a labelled condition (`ep.oracle_program`). |
| A noisy cue *identified* the mechanism (95 % Bayes routing). A cue-routed exact ridge matched the mechanism learner. | No cue. The per-context exact random-feature ridge is a control, and it scores ≈ 0 on every composite (§5). |
| "Composition" was *parallel juxtaposition* of independent per-slot mechanisms. A per-slot learner trivially solves novel combinations. | Composition is *functional* (sequential): y = P_c(P_b(P_a(x))). Every output depends on 2d+1 inputs through d nested unknown nonlinear maps. |
| Mechanisms were smooth tanh nets of 3-d inputs: random features approximate them. | Primitives are random permutive 3-way lookup rules with **no first-order structure**. Each output is uniform given any single input token, so linear / additive models get exactly chance and memorisers need V^(2d+1) patterns. |
| Memory never bound (C-R6-7). | Per-task data (96 tapes) covers ~15 % of depth-2 and < 0.5 % of depth-3 patterns. Held-out tasks give 8 tapes. |
| Primitives were learned in one context and might not work in another (the CompoSuite coverage failure). | Permutive rules preserve the uniform measure. Every intermediate tape is locally i.i.d. uniform, so a primitive learned anywhere is valid everywhere. Discovery and composition are isolated from coverage. |

**World.**
- A cyclic tape x ∈ {0..V−1}^L (default V = 6, L = 12).
- K hidden primitives (default 8). Each is a radius-1 rule y_i = T_k[x_{i−1}, x_i, x_{i+1}] drawn from the balanced
  left- or right-permutive rules (built from stacked random Latin squares).
- A task is a program (p_1, ..., p_d), applied in order.

**Stream (curriculum preset, 32 tasks, seed 0 shown in `python -m dni.teams.D.tier2.t2tape 0`).**

| Phase | Tasks | DIRECTIVE §9 ability |
|---|---|---|
| 1 | depth-1 tasks for the 4 *shown* primitives | (1) discover |
| 2 | 10 depth-2 tasks over the 6 base primitives, including 2 *latent* primitives that never appear alone | (1)(2) discover inside compositions, reuse |
| 3 | 8 depth-3 tasks; a *macro* (one trained pair) appears in 4 of them | (4) higher-level mechanisms |
| 4 | 6 tasks containing 2 *late* primitives never seen before | (6) recognise a new mechanism is needed, (5) keep old ones |
| 5 | 4 recurrences (same ctx, fresh tapes) | retention |

**Held-out capabilities (23 + 3).** Never trained, each with k = 8 adaptation tapes and 200 test tapes.

| Group | Count | Content |
|---|---|---|
| h2 | 6 | novel pairs; half are reversals of trained pairs |
| h3 | 6 | novel triples |
| hmacro | 3 | macro in new contexts |
| hlate | 4 | late primitives in new contexts |
| hprim | 4 | each latent and late primitive **alone** |
| h4macro | 3 | depth-4 programs containing the macro, deeper than anything trained |

**Score.** Chance-normalised token accuracy, nacc = (acc − 1/V)/(1 − 1/V): 0 = chance, 1 = exact.

## 2. Protocol (`harness.run`)

Learner API:
- `learn(ctx, x, y)` for each stream task.
- `predict(ctx, x)`.
- `adapt(ctx, x, y)` for a held-out ctx. It runs on a deepcopy and receives only the k-shot set.
- Optional `stats()` and `program(ctx)`.

Data and scoring:
- x is the int token tape (render "onehot"), or MNIST digit images per token (render "mnist": train-split images in
  the stream, validation-split images in val/test; the official test set is never loaded).
- A[r, t] is filled after every `eval_every` tasks on each learned capability's TEST split.
- Held-out columns are filled at the end, after `adapt`.
- `dni.lab.scorecard.scorecard` gets `heldout` = the held-out columns. Group means are reported separately; never
  average trained and held-out.

**Conditions (report them separately).**
- **Main:** opaque ctx.
- **ORACLE-LAYOUT:** `ep.oracle_program` given (ctx → program); labelled "oracle".
- **Retrieval:** any learner that answers from stored tapes (kNN) is a retrieval arm and must be reported as such.

**Presets.**

| Preset | Setting |
|---|---|
| calib | default |
| shuffled | phases 1-3 interleaved, no curriculum |
| big | V 8, L 16, K 11, more tasks |
| mnist | perceptual tokens |
| lowdata | 32 tapes per task, k = 4 |
| scrambled | tape positions shown through one fixed secret permutation: the geometry (which positions a mechanism reads) is hidden too — the strictest no-layout condition |

**What is public in the main condition.** The data format: a cyclic 1-D tape of V-ary tokens (like "this is a
32×32 image"). This is an inductive bias a learner may exploit (convolutions, local modules). It is *not* the
mechanism layout (which primitives, in which order, for which task). A critic can fairly call adjacency a partial
layout; `scrambled` removes it, and every result should eventually be reported there too (§6).

**Seeds.**
- Dev seeds 0-9 are public and used for tuning and calibration.
- Confirmation runs must use evalx-drawn sealed seeds (≥ 2^32).
- This module never derives sealed seeds.

## 3. What a solution must show (the six abilities, as measured here)

| Ability (§9) | Measurement |
|---|---|
| discover elementary mechanisms | `hprim` (latent / late primitive alone, k-shot) + module-primitive alignment (learner-side diagnostic) |
| reuse in unfamiliar contexts | `h2`, `hlate` |
| combine to solve novel tasks | `h3`, `hmacro` |
| higher-level mechanisms | `h4macro` (depth 4 > trained depth), plus search effort with / without macros |
| preserve lower-level mechanisms | forgetting of d1 / d2 capabilities across phases 3-5 (scorecard retention block) |
| recognise a new mechanism is needed | growth events vs true novelty (learner-side), and acquisition on `late` tasks |
| capability growth vs mechanisms | held-out group means vs library size over the stream (`heldout_at`) |

## 4. Controls (`controls.py`; all on the same data)

**Memorisers (retrieval / fixed features).** These are per-ctx, so new data never touches other contexts.
- `knn_r{1,2,3}`: per-ctx kNN over cyclic windows of radius r, shared across positions.
- `rf_r{1,2,3}`: per-ctx **exact** ridge on 2,048 fixed random ReLU features of radius-r windows, shared across
  positions.
- `rf_global`: exact ridge on random features of the whole tape.

**Monolithic networks.** A translation-equivariant conv net (4 circular conv layers, kernel 3, width 64, FiLM from a
learned 16-d context embedding; ≈ 59 k parameters, about the size of an 8-module library).
- `conv_fresh`: per ctx; the plasticity reference.
- `conv_joint`: i.i.d. multi-task training on all stream data (upper reference). Held-out adaptation fits only a new
  embedding, a CAVIA / HNET-style latent-task fit.
- `conv_joint_ftall`: as `conv_joint`, but held-out adaptation fine-tunes everything.
- `conv_replay`: sequential, with a 512-tape reservoir.
- `mlp_joint`: a flat MLP over the tape plus the embedding.

**ORACLE-LAYOUT.**
- `oracle_nmn`: one radius-1 module per primitive index, trained jointly through the *given* programs. Held-out tasks
  are answered zero-shot from the given program.

## 5. Calibration (dev seeds; run ids in LOG.jsonl, Team D)

Scores: seed-mean chance-normalised token accuracy on TEST splits; held-out groups after k = 8-shot adaptation on a
copy of the learner. Full table (every arm and preset): `dni/teams/D/PROGRESS.md` "Results" (generated by
`dni/teams/D/summarize.py` from `dni/teams/D/runs/t2_*.json`).

Calibration presets (`calib`, `scrambled`); every other preset is in PROGRESS.md:

| preset | arm | seeds | d1 | d2 | d3 | late | h2 | h3 | hmacro | hlate | hprim | h4macro | avg forgetting | held-out program recovery | modules (aligned) | total params | CPU-s/seed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| calib | conv_fresh | 3 | 0.591 | 0.048 | 0.003 | 0.029 | 0.006 | 0.001 | -0.002 | -0.000 | 0.045 | 0.004 | - | - | - | 1681512 | 197 |
| calib | conv_joint | 3 | 0.385 | 0.033 | 0.005 | 0.020 | 0.002 | 0.003 | -0.004 | 0.002 | 0.000 | 0.002 | - | - | - | 60486 | 183 |
| calib | conv_joint_ftall | 3 | 0.385 | 0.033 | 0.005 | 0.020 | 0.006 | 0.001 | -0.003 | 0.001 | 0.037 | -0.003 | - | - | - | 60486 | 186 |
| calib | conv_replay | 3 | 0.252 | 0.011 | 0.002 | -0.001 | -0.001 | 0.003 | 0.001 | 0.002 | -0.003 | -0.002 | 0.056 | - | - | 60486 | 188 |
| calib | egl | 5 | 0.997 | 0.990 | 0.976 | 0.979 | 0.986 | 0.977 | 0.972 | 0.971 | 0.995 | 0.952 | 0.000 | 1.000 | 8.0 (8.0) | 28464 | 86 |
| calib | egl_nodefer | 5 | 0.997 | 0.851 | 0.971 | 0.817 | 0.985 | 0.975 | 0.965 | 0.971 | 0.995 | 0.942 | -0.014 | 1.000 | 8.0 (8.0) | 28464 | 58 |
| calib | egl_nomacro | 5 | 0.997 | 0.989 | 0.971 | 0.978 | 0.985 | 0.975 | 0.965 | 0.969 | 0.995 | -0.000 | 0.000 | 0.885 | 8.0 (8.0) | 28464 | 74 |
| calib | egl_r2 | 5 | 0.002 | -0.001 | 0.000 | 0.002 | -0.002 | -0.001 | -0.003 | 0.001 | -0.001 | 0.001 | 0.000 | - | 0.0 (0.0) | 0 | 9 |
| calib | egl_t05 | 3 | 0.997 | 0.988 | 0.963 | 0.973 | 0.979 | 0.967 | 0.954 | 0.959 | 0.993 | 0.925 | 0.000 | 1.000 | 8.0 (8.0) | 28464 | 100 |
| calib | knn_r1 | 5 | 0.998 | 0.010 | 0.001 | 0.009 | 0.003 | -0.001 | -0.005 | 0.002 | 0.297 | -0.001 | - | - | - | 0 | 1 |
| calib | knn_r2 | 5 | 0.533 | 0.150 | 0.002 | 0.082 | 0.005 | 0.002 | 0.001 | 0.001 | 0.124 | -0.002 | - | - | - | 0 | 1 |
| calib | knn_r3 | 5 | 0.312 | 0.074 | 0.002 | 0.042 | 0.004 | 0.001 | -0.001 | 0.003 | 0.087 | -0.003 | - | - | - | 0 | 1 |
| calib | mlp_joint | 5 | 0.002 | -0.001 | -0.002 | 0.000 | -0.001 | 0.000 | 0.003 | -0.003 | 0.002 | 0.002 | - | - | - | 138360 | 60 |
| calib | oracle_nmn | 5 | 1.000 | 1.000 | 1.000 | 0.992 | 1.000 | 1.000 | 1.000 | 0.992 | 0.998 | 1.000 | - | 1.000 | - | 46128 | 29 |
| calib | rf_global | 5 | 0.014 | -0.000 | 0.001 | 0.002 | 0.001 | -0.001 | 0.003 | -0.002 | 0.002 | -0.004 | - | - | - | 4128768 | 1 |
| calib | rf_r1 | 5 | 0.998 | 0.012 | -0.001 | 0.011 | 0.004 | 0.000 | -0.004 | 0.001 | 0.295 | 0.000 | - | - | - | 344064 | 20 |
| calib | rf_r2 | 5 | 0.585 | 0.156 | 0.003 | 0.083 | 0.005 | 0.000 | -0.004 | 0.000 | 0.092 | -0.003 | - | - | - | 344064 | 20 |
| calib | rf_r3 | 5 | 0.284 | 0.028 | 0.004 | 0.017 | 0.005 | 0.001 | -0.007 | -0.001 | 0.038 | -0.000 | - | - | - | 344064 | 20 |
| calib | soft_modular_joint | 3 | 0.133 | 0.002 | 0.002 | 0.002 | 0.001 | 0.001 | -0.000 | -0.002 | 0.007 | 0.003 | - | - | - | 36812 | 750 |
| scrambled | egl | 3 | 0.002 | -0.000 | -0.001 | 0.003 | -0.000 | -0.003 | -0.001 | -0.002 | -0.000 | 0.006 | 0.000 | - | 0.0 (0.0) | 0 | 0 |
| scrambled | eglg | 5 | 0.997 | 0.988 | 0.970 | 0.978 | 0.984 | 0.975 | 0.959 | 0.968 | 0.994 | 0.946 | 0.000 | 1.000 | 8.0 (8.0) | 28464 | 75 |
| scrambled | knn_r3 | 3 | 0.011 | 0.001 | 0.002 | 0.002 | 0.003 | -0.000 | -0.002 | -0.005 | 0.006 | -0.002 | - | - | - | 0 | 1 |
| scrambled | oracle_nmn | 3 | 0.016 | -0.001 | 0.004 | 0.000 | 0.003 | 0.001 | -0.002 | -0.005 | -0.001 | 0.003 | - | 1.000 | - | 46128 | 29 |

**Reading.**
- **Random features and memorisers do not solve it.**
  - Per-context exact RF ridge and kNN over windows of the right radius *memorise* depth-1 rules: radius 1, 216
    patterns, d1 ≈ 1.0.
  - They score ≤ 0.16 on trained depth-2 tasks, ≈ 0 on depth 3, and ≤ 0.01 on every held-out composite.
  - With 8 shots, a single primitive alone (hprim) reaches only ≈ 0.3.
  - Global RF on the whole tape is ≈ 0 everywhere.
  - This is the sample-complexity separation the design intends: memorisers need ~V^(2d+1) patterns per composite.
- **Monolithic networks do not solve it.**
  - Monolithic conv / MLP nets, including i.i.d. joint multi-task training, do not even *acquire* the trained
    composites from 96 tapes per task.
  - Held-out adaptation, whether embedding-only or full fine-tune, stays ≈ 0.
- **Learned soft modularity does not solve it.** It uses EGL's exact module class and interface, but
  gradient-learned structure, and stays ≈ 0 on composites.
- **ORACLE-LAYOUT is ≈ 1.0.** The task is solvable exactly once the decomposition is known, so the gap between
  ≈ 0 and ≈ 1 is entirely the *discovery* problem.
- **A no-layout learner can close the gap.** The Team-D prototype EGL scores ≥ 0.95 on every held-out group
  (PROPOSAL_D1).

**Known limitations of v1.**
- The default condition declares the tape geometry; `scrambled` removes it.
  - There, ORACLE-LAYOUT (programs given) and EGL v0 score ≈ 0.
  - EGL plus geometry discovery (`learner/geometry.py`) recovers calib-level scores. It assumes only that *some*
    1-D local order exists.
- The module class "radius-1 rule" is exactly the generator's. A learner with that bias has an advantage that real
  data will not give. Planned harder variants:
  - mixed radii;
  - perceptual tokens (`mnist`, generator ready, not yet calibrated);
  - non-measure-preserving primitives (re-introduces the coverage problem);
  - depth > 4.
- Small numbers: K = 8 primitives, 32 stream tasks, 26 held-out programs per seed. Use ≥ 5 dev seeds and report
  per-group minima.

## 6. How other teams should use it

1. Wrap the learner in the harness protocol and run
   `python -m dni.teams.D.run_t2 --arm <yours>` (add a branch in `run_t2.build`), or call `harness.run` directly.
2. Report every held-out group separately, plus retention (forgetting of d1/d2 across phases 3-5), plus
   total / active parameters.
3. State whether the learner used the declared geometry. Report `scrambled` if it did.
4. Retrieval learners (anything answering from stored tapes) are labelled retrieval. The oracle condition is labelled
   ORACLE-LAYOUT.
