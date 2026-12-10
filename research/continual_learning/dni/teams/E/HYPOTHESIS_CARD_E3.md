# Hypothesis card E3 — do learned features ADD to the strongest exemplar-free base? (written before any E3 run)

Date: 2026-12-10 07:45 UTC. Coordinator's brief after wave 1 (commit 20efed123). Discovery mode: dev / validation
data only. CPUs 52-53. Budget: about 3-4 h wall time.

## Hypothesis H-D7 (proposed id; RQ-B on Tier 1 via RQ-D)

**Statement.** Slow-EMA-learned residual features ψ, concatenated with a frozen random dictionary φ_rf (2,048-d,
declared at t = 0), raise the accuracy of an exact cumulative ridge head over [φ_rf ‖ ψ]. The ψ-blocks of the head's
statistics are moved at every consolidation step by an affine map fitted on the stored samples' drift. The claimed
gain is over held-out validation images, and it holds **against a wider random dictionary given the same total
persistent bytes**.

## Arms (identical stream, seeds 0 / 1 / 2)

| arm | what it is | persistent state |
|---|---|---|
| **RF-2048** (base) | 8 random conv families, exact ridge head, λ = n/1000 | Gram 2049² fp32 + B |
| **RF-wide** (killer baseline) | 12 random families = 3,072-d on CIFAR; 10 families = 2,560-d on MNIST; exact ridge | ≥ the learned system's bytes |
| **CAT-T** (the hypothesis) | ridge over [φ_rf ‖ ψ_EMA]; ψ-statistics linearly transported by stored anchors | Gram 2305² + 2 nets + store (M = 2,000) + anchor features |
| CAT-T+charge | CAT-T + the anchor-fit residual covariance added (linN-style) | same |
| CAT-stale | CAT without transport | same |
| ψ-ridge | transported ridge over ψ only | same |
| NET | the slow network's own head: ER + stable EMA, the classic continual learner | 2 nets + store |
| retrieval-on | kNN5 / NCM over the store in ψ, φ_rf and [φ_rf ‖ ψ] spaces | as CAT-T |
| JOINT | the same network and budget trained jointly; its head, and exact ridge over [φ_rf ‖ ψ_joint] | reference only |

## Budget fix (required before the claim)

Wave 1 used 3 epochs, constant LR and no momentum: CIFAR joint 0.317, undertrained.

E3 uses:
- 10 epochs per task, SGD with momentum 0.9 and weight decay 5e-4;
- cosine LR restarted per task, from 0.05;
- crop and flip augmentation; batch 32 stream + 32 store.

JOINT gets the same number of SGD steps and images. MNIST uses 5 epochs per task.

## Outcome branches and what each would mean

1. **CAT-T > RF-wide**, by more than the seed spread (≥ 2/3 seeds and a mean gain ≥ 0.01). Learned features add
   intelligence that more random features at the same bytes cannot buy.
   - This is the first positive Tier-1 RQ-B result.
   - Next steps: scale up ψ, and test it on Team D's Tier-2.
2. **RF-2048 < CAT-T ≤ RF-wide.** Learned features add over the base, but no more than random width at the same
   bytes. This is **the decisive negative for RQ-B on Tier 1**: feature learning is not worth its bytes.
3. **CAT-T ≤ RF-2048.** Transport and drift destroy what the features learn. Compare with CAT-stale and JOINT-cat to
   tell whether the problem is transport or forgetting.
4. **Split result** (e.g. MNIST positive, CIFAR negative). Report it per regime. MNIST rotations was the only
   wave-1 regime where consolidation beat every comparator.

## Killer baseline

RF-wide at matched persistent bytes. It counts the learned system's Gram, B, two networks, store and anchor features,
all in fp32 or uint8. RF-wide is rounded **up** to whole families, so the byte comparison favours the control.

## Also reported

- acquisition, forgetting and plasticity (task-IL acquisition vs a fresh network; CIFAR seed 0 and all MNIST seeds);
- novel-class probe on the 20 never-trained CIFAR classes (5 / 50-shot NCM, 50-shot ridge) in every feature space;
- unseen rotations for MNIST;
- retrieval-on vs retrieval-off.

## Kill / decision rule (fixed now)

- If CAT-T − RF-wide ≤ 0 on the mean over 3 seeds in both tiers, H-D7 is refuted (discovery), and I report branch 2
  or 3 plainly.
- If it is positive on one tier only, I report branch 4.
- No hyperparameter is tuned on validation after seeing E3 results. The only free choices are listed above and fixed
  here.

## Addendum (08:24, before any smooth-rotation result): MNIST artifact control

Team H found that `mnist_shift`'s nearest-neighbour rotation leaves an angle-specific pixel fingerprint (LOG
8ddf0cd0eb70). As the coordinator requested, every MNIST-rotation arm also runs on `rot_mode="smooth"` (kind
`mnists`): same seeds, same transforms, same images, anti-aliased rotation. The wave-1 DER++ M=400 claim (cls_lab,
seeds 0-1) is re-run on smooth as well. Results are reported side by side. The decision rule above applies to each
mode separately. A "nearest-only" MNIST win does not count as a positive.
