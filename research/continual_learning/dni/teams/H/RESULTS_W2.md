# Team H wave 2 — can versioned growth close its label-free selection gap?

**Answer: no.** On class-incremental streams, no archive-free selector beats the single joint exact head.
- The only selector that ties it is the joint head itself, used to pick the version: +0.002 ± 0.001 on CLIP, 3 seeds;
  −0.002 from scratch, 2 seeds.
- **By the coordinator's kill criterion, versioning adds nothing on class-IL.**
- On smooth rotations (domain-IL) versioning also loses: 0.855 against a single random-feature exact head at 0.8685.

Most of the "selection gap" cannot be closed by any selector on these features. The oracle number is task-incremental
accuracy, and label-free class-IL is a 100-way problem: a nonlinear joint classifier trained on *all* data reaches
only 0.80 on CLIP.

Setup: cards in `HYPOTHESIS_CARDS_W2.md`, written before the runs. Discovery mode, validation splits, CPUs 48-49 with
one thread. LOG run ids:

| stream | seed | run id |
|---|---|---|
| CLIP | 0 | 22fe7ffb2057 |
| CLIP | 1 | a36284287a21 |
| CLIP | 2 | d94fc7f5ce8b |
| from scratch | 0 | a0b7e0d255c2 |
| from scratch | 1 | 606fde918468 |
| smooth rotations | 0 | bd32fd80b9d5 |

## 1. What was run

**Versions.** Per task, a frozen block (CLIP: a 512→256 MLP hidden layer; from scratch: RD's `Family(16, 2)` conv
block; rotations: a 784→256 MLP hidden layer). Each block is trained on its own task only. It has an exact ridge
readout, and per-version statistics calibrated on a held-out 10 % of its own task.

**Selectors** (all archive-free):

| family | selectors |
|---|---|
| own-space | calibrated energy (z-score / quantile); own-space Gaussian typicality (z / quantile) |
| shared-space generative | per-version Gaussian mixture (`qda_task`, raw / z); pooled LDA over all seen classes; per-class shrunk covariance (FeCAM-like, CLIP final only) |
| exact heads over shared features | the joint head's per-task max and sum (`ridgeP_max` / `_sum`); ridge over the raw CLIP features h; an exact task head (rotations) |
| other | a selector head over version summaries trained on **synthetic samples from stored Gaussians**; a soft product of joint and version scores (`poe`); NC-route (task centroids); the sum of calibrated z-scores (`comb_z`) |

**Baselines.**
- the joint exact head over the shared features: P (equal-width random bank), ridge over h, pooled LDA;
- the random-feature exact head (on scratch: the killer baseline, 8 random families, 2048-d);
- replay at equal bytes (an MLP with a reservoir; on scratch, RD's run `e1_mono-rep_s0_m5500`);
- NC-route.

**Information side, evaluator-side witnesses using all data:**
- W_err: task-ID error of an MLP trained on all data;
- LB̂: the mean pairwise witness error. By HYPOTHESIS_CARDS_W2 §B this is a plug-in *lower* bound on the Bayes task-ID
  error;
- a 100-way MLP trained jointly on all data.

## 2. Results (final average accuracy, class-IL unless noted)

**CLIP Split CIFAR-100, 10 × 10, seeds 0-2.**

| arm | final (mean, per seed) | selection acc | note |
|---|---|---|---|
| versioned + **oracle** task id (task-IL) | 0.955 (0.953, 0.953, 0.960) | 1 | not attainable label-free (see §3) |
| **versioned + joint head as selector** (`ridgeP_max`) | **0.7765** (0.780, 0.777, 0.773) | 0.792 | best label-free |
| **joint exact head P** (random bank 2560, archive-free) | **0.7744** (0.777, 0.774, 0.772) | — | paired diff **+0.0021** (+0.0032, +0.0026, +0.0006) |
| versioned + soft PoE (P + version scores) | 0.759 | 0.766 | below P |
| versioned + pooled LDA / ridge-over-h selection | 0.748 / 0.749 | 0.765 | |
| joint ridge over h / pooled LDA (100-way) | 0.744 / 0.745 | — | |
| per-class covariance (FeCAM-like): versioned / 100-way | 0.749 / 0.743 | 0.765 | final only |
| versioned + per-version Gaussian (`qda_task`) | 0.712 | 0.729 | |
| versioned + calibrated z-sum (`comb_z`) | 0.728 | 0.737 | |
| versioned + synthetic-sample selector head | 0.666 | 0.681 | |
| versioned + own-space typicality / energy | 0.637 / 0.624 | 0.649 / 0.628 | |
| versioned + NC-route (task centroid) | 0.342 | 0.355 | |
| replay MLP at equal bytes: 7.1 MB (3,445 items) / 20.3 MB (9,882 items) | 0.694 / 0.734 | — | forgetting 0.25 / 0.20 |
| *evaluator reference:* 100-way MLP on all data | 0.799-0.802 | — | the achievable ceiling for these features |
| *witnesses:* task-ID W_err / LB̂ | 0.207-0.215 / 0.059-0.063 | — | the joint head's task-ID error is 0.206-0.214 |

**Split CIFAR from scratch** (RD's 8-task stream; learned conv blocks; seeds 0-1).
- Versioned + oracle (task-IL): 0.717.
- Versioned + joint-head selector: 0.391 (0.401, 0.382).
- Killer baseline (random 2048-d exact head): **0.393** (0.404, 0.382). Paired diff **−0.0016**.
- Versioned + LDA on random features: 0.387. Own-space selectors: 0.16-0.29. NC-route (pixel / random-feature
  centroid): 0.13.
- Equal-byte replay (RD, 5,500 images, 16.8 MB): 0.3915 (seed 0). The versioned learner needs 3.3 MB for its versions
  plus 17.6 MB for the selector's statistics.
- Information: a CLIP witness on the *same images* has task-ID error 0.17-0.18 (LB̂ 0.056-0.060). The learner's best
  selection error is 0.54. **Here the gap is representational:** from-scratch features cannot identify the task, while
  the images can.

**Smooth-rotation mnist_shift** (domain-IL, 20 tasks, seed 0).
- Versioned + oracle: 0.8965.
- Best label-free versioned: comb_z 0.855; exact task head 0.850.
- **Single joint random-feature exact head (equal width): 0.8685.**
- Replay at equal bytes (19.4 MB holds the whole stream): 0.862. Replay with 2,000 images: 0.824. NC-route: 0.673.
- Selection accuracy is only 0.43-0.47, but a wrong pick costs little: a neighbouring rotation's column transfers
  (class-IL has no such mercy).
- W_err 0.45, LB̂ 0.095 (40 pairs).

## 3. Why the gap does not close (Proposition W2-1, [THM-ours], elementary)

Setting: class-incremental learning with disjoint task label sets; σ is any selector; J is any reference classifier;
τ_J is the task of J's predicted class.

**(a) Selection caps accuracy.** acc(versioned) ≤ P(σ correct). A wrong version can only output a wrong class.

**(b) With the joint head as selector.** If σ = τ_J, then

  acc_V − acc_J = P(τ_J correct)·[P(V correct | τ_J correct) − P(J correct | τ_J correct)] ≤ P(τ_J correct) − acc_J.

*Proof.* acc_V = P(σ correct, V correct) ≤ P(σ correct). J correct implies τ_J correct, so acc_J = P(τ_J correct)·
P(J correct | τ_J correct). Subtract, and use P(V correct | ·) ≤ 1. ∎

**Numbers.**
- On CLIP the headroom in (b) is only **0.014-0.022**. Whenever the joint head gets the task right, it already gets the
  class right 97.3-98.3 % of the time, and the versions manage 97.6-98.4 % on those inputs.
- The inputs the versions classify better are exactly the ones whose *task* is confusable, and those are misrouted.
- By (a), every other selector is ruled out before the readouts matter. Their task-ID accuracy (≤ 0.765 on CLIP) is
  below the joint head's *class* accuracy (0.774).
- On scratch the headroom is 0.056-0.069, but no selector reaches the joint head's task-ID accuracy (0.46), so none can
  use it.

**How much could close, in principle.**
- The Bayes task-ID error lies in [LB, W_err]. On CLIP that is roughly [0.06, 0.21]. The joint head's 0.206 is already
  at W_err, the error of an MLP witness trained on all the data.
- The 100-way MLP trained on all data gives the best achievable estimate of label-free accuracy on these features:
  0.80. That is 0.025 above the archive-free joint head, so **≈ 87 % of the 0.18 "selection gap" (0.955 − 0.7765) is the difference
  between task-IL (10-way) and class-IL (100-way) difficulty.** No selector over these versions can recover it.
- What is left (≤ 0.025) would need a better shared nonlinear classifier, with an archive or a better representation,
  not better selection.

## 4. Verdicts on the cards

| card | verdict |
|---|---|
| H-H4 (≥ 50 % of the CLIP gap closed) | **refuted** (discovery, 3 seeds). Best 0.7765. Prediction "best 0.79-0.81" was too optimistic. Closable ≤ 0.025 by the all-data reference |
| H-H5 (versioned beats the joint exact head on class-IL) | **refuted, kill criterion met.** +0.002 on CLIP (3 seeds, within seed spread); −0.002 from scratch |
| H-H6 (from scratch, versioned beats killer 0.4035 and equal-byte replay) | **refuted** (2 seeds). 0.391 vs 0.393 / 0.3915 |
| H-H7 (smooth rotations: versioned near oracle and ≥ the global head and replay) | **refuted** (1 seed). 0.855 vs 0.8685 (global head) and 0.862 (replay); oracle 0.8965 |

## 5. What this means for the developmental family

- Versioned growth keeps its *guarantees*: zero version forgetting and fresh-level plasticity (H-T3(b)).
- But label-free it is **never better than one joint exact head over the shared features**, because selection caps it
  (W2-1(a)) and the joint head is already the best archive-free selector.
- Versioning pays only where:
  - tasks are separable from x (permutation streams: isolation + a trivial router, K-A); or
  - task-pure context or task ids are legitimately available at inference (task-IL deployments, RI Q3 windows).
- The remaining class-IL gain must come from **better shared representations or nonlinear joint training** (≤ 0.025 on
  CLIP; large from scratch, where CLIP-level task identification is possible but random / learned-per-task features
  get 0.46). It will not come from selectors over versions.
