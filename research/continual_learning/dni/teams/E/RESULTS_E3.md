# E3 — do slow-learned features ADD to the strongest exemplar-free base? (H-D7)

Card, written before the runs: `HYPOTHESIS_CARD_E3.md`, including the 08:24 smooth-rotation addendum. Code:
- `e3_lab.py`: main / joint / fresh;
- `e3_width_sweep.py`;
- `e3_aggregate.py`.

Data: `res_e3/*.json`. Discovery mode: validation data only.

## Protocol (fixed in the card)

**Base.**
- 8 random conv families (2,048-d), declared at t = 0: the critic's construction, with scales fixed on task-0 data.
- Exact cumulative ridge head, λ = n/1000. Prediction is restricted to the classes seen so far, with no task id.

**Added: ψ.**
- The penultimate layer (256-d on CIFAR, 128-d on MNIST) of a CNN trained continually:
  - ER, with stream batch 32 + store batch 32;
  - a reservoir store, M = 2,000;
  - a stable EMA, τ = 0.6 task.
- Training budget: SGD momentum 0.9, weight decay 5e-4, cosine LR from 0.05 restarted per task. 10 epochs per task
  on CIFAR, 5 on MNIST.

**CAT heads** are exact ridge over [φ_rf ‖ ψ_EMA].
- After each task, the accumulated ψ-blocks of the statistics are moved by an affine map ψ_{t−1} → ψ_t. The map is
  fitted on the stored samples that survived since the last consolidation (anchors).
- CAT-T is plain transport. CAT-T+charge also adds the anchor-fit residual covariance (linN).
- CAT-stale has no transport.

**Killer baseline.**
- RF-wide: 12 families (3,072-d) on CIFAR, 39.0 MB, vs the learned system's 35.5 MB. That system = Gram 22.2 + two
  networks 5.1 + store 6.1 + anchor features 2.0 MB.
- 10 families (2,560-d) on MNIST: 26.3 MB vs 25.0 MB.
- Width sweep: 2,048 / 3,072 / 4,096 / 6,144-d.

**JOINT** uses the same network, optimiser and number of steps, trained jointly.

**MNIST** is run in both rotation modes:
- `nearest`: the original stream, with Team H's pixel-fingerprint artifact;
- `smooth`: anti-aliased rotations, same seeds / angles / images.

## Answer (discovery mode, 3 seeds per tier)

**CIFAR-100 from pixels: learned features do not beat more random features at matched bytes. This is the
decisive negative for RQ-B on Tier 1, as pre-declared (branch 2/3).**

- The pre-registered hypothesis arm CAT-T scores 0.372 ± 0.005. That is below RF-wide (0.417, −0.045, 0/3 seeds)
  and even below the RF-2048 base it extends (0.394, −0.021).
- The pre-declared variant CAT-T+charge scores 0.430 ± 0.005: +0.013 over RF-wide (3/3 seeds).
  - It needs 35.5 MB. RF-4096 (68.8 MB) reaches the same accuracy (0.432), and RF-6144 reaches 0.455.
  - So the learned features are worth less than 2× their bytes in random features.
- The classic continual learner's own head (ER+EMA, M = 2,000) scores 0.363, below RF-2048.

**MNIST rotations: learned features beat byte-matched random features in both rotation modes (branch 1 on this
tier).** They also beat random dictionaries with 2.7× and 6× the bytes, except one smooth seed that ties at 6×.
CAT-T vs RF-wide:

| mode | CAT-T | RF-wide | gain (seeds positive) | far unseen rotations |
|---|---|---|---|---|
| nearest | 0.917 | 0.877 | **+0.041** (3/3) | 0.763 vs 0.647 |
| smooth (no Team H fingerprint) | 0.923 | 0.889 | **+0.034** (3/3) | 0.785 vs 0.705 |

- RF-6144 (151 MB, 6× the learned system's 25 MB) stays below CAT-T:
  - nearest 0.903 (3/3 seeds below);
  - smooth 0.912 (2/3 seeds below, 1 tie);
  - far unseen rotations 0.685 / 0.759.
- The wave-1 claim (DER++ at M = 400, 3 epochs) **shrinks but stays positive** on the smooth stream:
  - vs smooth RF-2048: 0.908 / 0.891 vs 0.882 / 0.886 (+0.027 / +0.006, s0 / s1); on nearest it was +0.039 / +0.021.
  - far unseen rotations: 0.777 / 0.666 vs 0.709 / 0.645.
  - Against smooth RF-wide (0.894) it is not robust. The E3 CAT-T result is the claim that survives.

**Overall: a split result (card branch 4).** On the pre-registered CAT-T arm, H-D7 is refuted for CIFAR and
supported (discovery) for MNIST rotations.

## CIFAR-100 (seeds 0 / 1 / 2)

Final average over the 8 trained tasks, retrieval-off.

| head | final | acquisition | avg forgetting | task-IL acquisition | persistent bytes |
|---|---|---|---|---|---|
| RF-2048 (base) | 0.394 ± 0.009 | 0.510 | 0.133 | 0.697 | 17.6 MB |
| **RF-wide 3,072 (killer baseline)** | **0.417 ± 0.008** | 0.530 | 0.129 | 0.712 | 39.0 MB |
| **CAT-T (hypothesis)** | **0.372 ± 0.005** | 0.655 | 0.323 | 0.744 | 35.5 MB |
| CAT-T+charge | 0.430 ± 0.005 | 0.642 | 0.242 | 0.760 | 35.5 MB |
| CAT-stale | 0.295 | 0.716 | 0.480 | 0.760 | 35.5 MB |
| ψ-only ridge (transported) | 0.326 | 0.631 | 0.349 | 0.724 | 35.5 MB |
| slow-net head (ER+EMA, M = 2,000) | 0.363 ± 0.014 | 0.594 | 0.265 | 0.763 | 11.3 MB |

**Random-width curve** (exact ridge, 3 seeds):

| width | 2,048 | 3,072 | 4,096 | 6,144 |
|---|---|---|---|---|
| final | 0.394 | 0.417 | 0.432 | 0.455 |
| bytes | 17.6 MB | 39.0 MB | 68.8 MB | 153.5 MB |

**Joint reference at the E3 budget.**
- The budget fix worked: joint head 0.578 (wave 1: 0.317; the critic's mono-joint: 0.459).
- Exact ridge over [φ_rf ‖ ψ_joint] reaches 0.541 (3 seeds; joint head 0.578 ± 0.001).

**Where the loss comes from** (seeds 1-2 diagnostic oracle: final ψ with exact statistics recomputed on the whole
archive; not deployable):
- The oracle reaches 0.452, versus 0.540 with jointly trained ψ. **Representation forgetting costs ≈ 0.09.**
- Transport costs ≈ 0.08 without the charge (CAT-T 0.372) and ≈ 0.02 with it (0.430).
- The anchor map explains only R² ≈ 0.83 of the per-task feature change on CIFAR (MNIST: ≈ 0.95).

**Plasticity** (seed 0: task-IL acquisition relative to a fresh network trained on that task alone, fresh mean
0.620):
- Every head acquires at least as well as a fresh network (ratio 1.14-1.24).
- The learned systems acquire best (CAT 0.74-0.76 vs RF 0.70-0.71) but forget 2× more (0.24-0.32 vs 0.13).

**Retrieval-on vs retrieval-off.** kNN5 / NCM over the 2,000-image store:
- in ψ: 0.324 / 0.351;
- in [φ_rf ‖ ψ]: 0.308 / 0.340;
- in φ_rf: 0.120 / 0.104.

All are below the retrieval-off exact heads (0.417-0.430).

**Held-out classes** (20 never-trained classes):
- 50-shot ridge probe: RF-wide 0.467, [φ_rf ‖ ψ] 0.457, RF-2048 0.445, ψ 0.443; joint ψ 0.540.
- NCM, which favours learned spaces: ψ 0.339 (5-shot) / 0.441 (50-shot) vs RF 0.18 / 0.22.
- Under the ridge probe, the continually learned representation transfers no better than random features.

## MNIST rotations (seeds 0 / 1 / 2; both rotation modes)

| head | nearest final | smooth final | nearest far-rotation | smooth far-rotation |
|---|---|---|---|---|
| RF-2048 | 0.867 | 0.880 | 0.632 | 0.687 |
| RF-wide 2,560 (26.3 MB) | 0.877 | 0.889 | 0.647 | 0.705 |
| RF-4096 (67 MB) | 0.895 | 0.904 | 0.666 | 0.737 |
| RF-6144 (151 MB) | 0.903 | 0.912 | 0.685 | 0.759 |
| **CAT-T (25.0 MB)** | **0.917 ± 0.001** | **0.923 ± 0.005** | **0.763** | **0.785** |
| CAT-T+charge | 0.917 | 0.923 | – | – |
| CAT-stale | 0.904 | 0.916 | – | – |
| ψ-only ridge | 0.899 | 0.902 | 0.731 | 0.746 |
| slow-net head (ER+EMA) | 0.912 | 0.917 | 0.771 | 0.773 |
| JOINT head / exact CAT ridge | 0.950 / 0.944 | 0.955 / 0.948 | – | – |

Other measurements:
- Forgetting: CAT-T 0.032 / 0.028 (nearest / smooth) vs RF-wide 0.038 / 0.035.
- Plasticity (acquisition / fresh): CAT-T 1.00 vs RF 0.96-0.97.
- Retrieval-on: kNN5 in ψ is 0.908 / 0.916, ≤ CAT-T retrieval-off.
- Oracle with the archive: 0.924 (nearest s2) / 0.934 (smooth). So transport costs only 0.007-0.011.
- Wave-1 replication on the smooth stream (cls_lab, M = 400, 3 epochs, s0 / s1):
  - DER++ 0.908 / 0.891;
  - store-only best 0.662 / 0.644;
  - unseen rotations 0.824 / 0.812; far rotations 0.777 / 0.666.

## What it means

- **Tier 1 / RQ-B on CIFAR-from-pixels is negative.** At this budget and memory, continually learned features,
  even with exact transported statistics, add at most what ≈ 2× more random bytes add. The pre-registered arm adds
  nothing.
  - The two measured causes are representation forgetting (−0.09 against joint features) and imperfect linear
    transport (−0.02 to −0.08).
  - Better transport alone cannot close the gap: the archive oracle (0.452) is only +0.02 above the charged
    head.
- **A learned representation clearly beats random features only where random features plus a linear head cannot
  represent the invariance** (rotation-multimodal classes). There, the gain holds:
  - on unseen rotations;
  - without the pixel artifact;
  - against 6× more random bytes.
- The next decisive question is not transport. It is whether the slow learner's **representation forgetting** on
  CIFAR (0.09) can be removed, for example with exact statistics also on intermediate layers, or growth that freezes
  consolidated ψ blocks (Team A / RD territory). Otherwise random width remains the better use of bytes on
  natural-image class streams.

## Caveats

- **The primary arm was fixed in the card.** CAT-T+charge's positive result is a pre-declared variant, not the
  hypothesis arm, and its margin (+0.013) is small.
- **Fresh-net plasticity** is CIFAR seed 0 only and MNIST every 4th task.
- **The archive oracle** exists for CIFAR seeds 1-2 and MNIST s2 / smooth s0-2 (added after seed 0 started).
- **Bytes** are counted in fp32. Both random dictionaries are deterministic from seeds, so their weights cost ≈ 0 bytes
  (generous to them). The learned system is charged for two networks, the store and the anchor features.
