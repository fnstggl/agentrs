# Team H wave 2 — hypothesis cards (written BEFORE any wave-2 run)

Question (coordinator, 2026-12-10): can versioned growth with exact per-version statistics close its label-free
selection gap? CLIP Split CIFAR today: oracle selection 0.956, label-free 0.780, single joint exact head 0.777.

## Framing (pre-registered)

1. **Label-free class-IL with versions is a 100-way classifier.** x ↦ selected version ↦ class inside it. So
   end-to-end accuracy ≤ the Bayes 100-way accuracy on whatever the selector and the readouts see.
2. The selection gap can close only to the extent that task identity is recoverable from x. Information bound
   (proved in §B below):

   Bayes task-ID error ≥ mean over task pairs of the pairwise Bayes error (uniform priors).

   It is estimated by plug-in with pairwise two-sample witnesses: `LB̂`. The achievable side is a multi-class
   task-ID witness trained on all data, evaluator-side: `W_err`.
3. **Decomposition control.** When a selector is itself a 100-way classifier (e.g. per-class Gaussians), its own
   100-way accuracy is reported next to "selector + version readouts". Versioning adds something only if the second
   beats the first *and* the joint exact head.

## Cards

| id | hypothesis | decisive test | prediction (written now) | kill |
|---|---|---|---|---|
| H-H4 | An archive-free selector built only from stored statistics closes ≥ 50 % of the CLIP selection gap (0.780 → ≥ 0.868) | CLIP Split CIFAR 10×10, seeds 0-2. Selectors: shared-space Gaussian (pooled / per-version / per-class shrunk covariance), own-space calibrated Gaussian typicality, calibrated energy, an exact selector head on synthetic samples drawn from stored Gaussians. Compare with LB̂ and W_err | **No.** Best label-free 0.79-0.81. W_err ≈ 0.10-0.15, so less than about 40 % of the gap is closable even in principle | best selector < 0.80 on the mean of 3 seeds |
| H-H5 | Versioned growth + the best selector beats the single joint exact head (ridge over CLIP h; P = random bank over h) and the equal-width random-feature exact head, on class-IL | same runs; paired difference over 3 seeds | small win, at most +0.03, which shrinks to ≈ 0 against the selector's own 100-way accuracy | **coordinator's kill:** no selector beats the joint exact head → "versioning adds nothing on class-IL" |
| H-H6 | From scratch (Split CIFAR, RD's 8-task stream, seed 0), versions with LEARNED frozen blocks + the best archive-free selector beat the killer baseline (random 2048-d exact head, 0.4035) and equal-byte replay (5,500 images, 0.3915, RD run e1_mono-rep_s0_m5500) | own-space selectors (calibrated typicality, energy); shared random-feature selectors (exact head P, SLDA); NC-route | **No.** Own-space selectors are poorly calibrated across versions (each block never saw other tasks). The best label-free result is ≈ the killer baseline's own selection | versioned ≤ 0.4035 |
| H-H7 | On smooth-rotation mnist_shift (domain-IL, 20 tasks), versioned + generative task selection is within 0.02 of oracle selection, and ≥ the random-feature exact head and equal-byte replay | `rot_mode="smooth"`, seed 0 | close to oracle (neighbouring rotations' columns transfer), but the random-feature exact head (one global head, no selection) is competitive | versioned < max(random-feature exact head, replay) |

## Archive-free discipline

Selectors may use only:
- frozen blocks;
- per-version statistics: class means, covariances, and score quantiles on a held-out slice of the version's own
  task, computed at birth;
- cumulative exact statistics of pre-declared features;
- synthetic samples drawn from stored Gaussian statistics.

They may not use any stored inputs. Witnesses (W_err, LB̂) are evaluator-side and may use all data.

## §B  Information bound used above [THM-ours, elementary]

**Claim.** For M tasks with input laws p_k and priors π_k,

  Bayes task-ID error ≥ (1/(M−1)) Σ_{i<j} ∫ min(π_i p_i, π_j p_j).

With π = 1/M this equals the mean over pairs of the pairwise (balanced) Bayes error, which is ½·mean(1 − TV_ij).

**Proof.**
1. At each x let q_k = π_k p_k / p(x), sorted so that q_(1) ≥ q_(2) ≥ ….
2. Σ_{i<j} min(q_i, q_j) = Σ_k (k−1) q_(k).
3. The pointwise Bayes error is 1 − q_(1) = Σ_{k≥2} q_(k) ≥ Σ_k ((k−1)/(M−1)) q_(k).
4. Integrate over x. ∎
