# Team D wave 2 — hypothesis cards

Written 2026-12-10, before any wave-2 run. CPU 54 only. Dev seeds only. Every run is recorded in LOG.jsonl.

## Card H-C4: pooled MDL acceptance with an explicit error model (EGL v1)

**Claim.**
- Replacing EGL v0's per-task absolute thresholds (τ_e = τ_g = 0.9) with minimum-description-length decisions recovers
  EGL's discovery where v0 failed (D-F4, D-F6, D-F9).
- The decisions use a symmetric-noise error model and cumulative count statistics per module, with evidence pooled
  across deferred tasks.

**v1, the changes relative to v0.**
1. **Modules are cumulative sufficient statistics.**
   - Each module is a count table N_j[window, y], and its function is the argmax.
   - This is functionally the radius-1 one-hot module (a v0 neural module fits such a table to 0.996).
   - Evidence from every later task that uses module j as its last step is added. This is monotone refinement.
2. **Decisions by code length (bits).**
   - Code length of a task under a program: CL = −Σ log p(y | prediction, ε̂), with ε̂ the ML symmetric-noise rate,
     plus ½ log₂ N. Unseen windows cost log₂ V.
   - Explain costs CL + |ρ| log₂(|Σ| + 1).
   - Grow costs the cross-validated CL + the program prior + DL(module) = V³ log₂ V bits.
   - Defer costs N log₂ V.
   - The minimum wins. There are no accuracy thresholds.
3. **Pooled growth.**
   - A new module may be paid for by *several* pending tasks: tasks whose prefix-window tables agree are pooled.
   - It is accepted iff Σ_i (raw_i − CL_cv,i) > DL(module) + priors.

**Predictions (seeds 0-2; noisy / lowdata / big96, plus calib regression).**

| Preset | Prediction | v0 reference |
|---|---|---|
| noisy (5 % target noise) | h2, h3 ≥ 0.85; hprim ≥ 0.85; ≥ 6/8 primitives aligned at ≥ 0.97 | h2 0.35, h3 0.20; thresholds 0.5: 0.87 / 0.69 |
| lowdata (32 tapes per task, 4 shots) | h2 ≥ 0.6 and h3 ≥ 0.4 | ≈ 0 |
| big96 (V 8, 96 tapes per task) | h2, h3 ≥ 0.8 | 0.10 / 0.02 |
| calib | within 0.03 of v0 on every held-out group, 0 forgetting on accepted contexts | — |

The calib prediction allows for refinement: refinement may change accepted modules, so forgetting is reported, not
assumed to be 0.

**Kill.**
- v1 below v0-with-thresholds-0.5 on noisy h3 (0.69).
- Or lowdata h2 < 0.3.
- Or calib drops by > 0.05 on any held-out group.

**Baselines.**
- v0 (recorded).
- The memorisers on the same presets: kNN radius 1-3, exact RF ridge (equal width 2,048), each a run.
- The oracle-layout NMN on the same presets.

**Budget.** ≤ 30 CPU-min per run.

## Card H-C3: perception discovered as the first library module (MNIST render)

**Claim.**
- On T2-TAPE `mnist`, each tape token is shown as an MNIST digit image (train-split images in the stream,
  validation-split images in tests), and the targets are symbols.
- EGL can build a *perception module* (image → token) without digit labels. It uses only the task feedback:
  1. initial clusters of the images;
  2. hard-EM refinement against the depth-1 tasks' rule tables (perceived tokens must make the outputs
     deterministic);
  3. a neural perception net trained on the inferred tokens;
  4. alignment of the perceptual frame to the symbolic output frame, found at the first composition (V! = 720
     relabelings scored by explanation code length).
- It then composes as on the token tape.

**Arms (all on the same episodes).**

| Arm | What it is |
|---|---|
| `eglp_pix` | learned perception: k-means on PCA pixels → hard EM with task feedback → MLP |
| `eglp_rf` | perception from k-means on fixed random ReLU features of equal width (no task feedback) → EGL v1. Random-feature control for the perception module. |
| `eglp_clip` | perception from k-means on frozen CLIP ViT-B/32 image embeddings → EGL v1. Pretrained-encoder control. |
| `clip_knn` | frozen CLIP ViT-B/32 + per-context kNN with perfect memory. Killer baseline, end to end, no composition. |
| `clip_ridge` | frozen CLIP + per-context exact ridge, on windows of 3 token embeddings. Killer baseline. |
| `rf_ridge_px` | equal-width (2,048) random features of pixel windows + per-context exact ridge. Killer baseline (F-K-3). |
| oracle perception | EGL v1 on the true tokens: the token-render result. Ceiling. |

**Predictions (seeds 0-2).**
- `eglp_pix`: h2, h3 ≥ 0.7, i.e. perception errors compound with depth.
  - Perception accuracy (best permutation) ≥ 0.9.
  - It beats every killer baseline by ≥ 0.5 on held-out composites, where the killer baselines are expected to be
    ≈ 0: they memorise and cannot compose.
- **Feature-learning question (the honest one).**
  - Does task-feedback perception (`eglp_pix`) beat frozen-CLIP clustering (`eglp_clip`) and random-feature
    clustering (`eglp_rf`)?
  - Prediction: `eglp_clip` ≥ `eglp_pix` > `eglp_rf` on held-out groups. Learning features is then *not* the bottleneck
    when a good pretrained encoder exists. We will say so.

**Kill.**
- `eglp_pix` perception accuracy < 0.8 or h3 < 0.3: perception discovery from task feedback fails.
- Or `eglp_rf` within 0.05 of `eglp_pix`: learning perception adds nothing over random features.

**Budget.** ≤ 30 CPU-min per run. CLIP embeddings are computed once per seed and cached in `dni/models/` (gitignored),
or in the team scratch directory.

---

## Outcomes (appended after the runs; details in PROGRESS.md "Wave 2" and "Final")

### H-C4: all predictions met (5 seeds), no kill criterion triggered

| Preset | h2 / h3 |
|---|---|
| noisy | 0.997 / 0.996 |
| lowdata | 0.906 / 0.875 |
| big96 | 0.998 / 0.995 |
| calib | no regression (0.999 / 0.999) |

- **Ablations.** Refinement is the key ingredient. Pooling helps only in low data.
- **Not predicted.** The ORACLE-LAYOUT neural NMN is beaten by layout-free EGL v1 in low data.

### H-C3: partially met (final v3, 5 seeds)

- **Learned-pixel perception.** 0.900 without refinement, 0.940 with composition refinement. The supervised-label
  ceiling for the same net is 0.945.
- **h2 / h3 ≥ 0.7:** not met for learned pixels (0.725 / 0.630). Met for the CLIP front end (0.887 / 0.848).
- **Killer baselines.** All are ≈ 0 on held-out composites.
- **Feature ranking with equal feedback: CLIP > learned > random features.** The prediction holds, but it means
  learned features lose to a frozen pretrained encoder.
- **Kill criteria.** Not triggered: random features are below learned features with the same feedback.

### New H-C5: supported (5 seeds)

| Variant | Perception | h2 |
|---|---|---|
| composition refinement | 0.940 | 0.725 |
| self-training | 0.897 | 0.489 |
| none | 0.900 | 0.460 |
