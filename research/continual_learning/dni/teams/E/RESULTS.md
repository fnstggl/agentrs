# Team E — discovery results (RQ-D / H-D1, H-D3 … H-D6)

Discovery mode: dev / validation data only, never the official test sets. Every number is accuracy on **validation
images that no store ever contains**. Tables come from `aggregate.py table|seeds`; per-run JSON is in `res/`; runs are
recorded in `dni/lab/LOG.jsonl` (team E; run ids in `decisions/run_ids.jsonl`).

Definitions:
- **Retrieval-disabled** = the slow learner's parametric head.
- **Retrieval-enabled** = kNN or NCM over the learner's store, in the learner's own features.
- **Retrieval-only** = kNN or NCM over the same item-identical store, in raw or random-network feature space. The
  best of 6 options is chosen on validation, which favours the baseline.
- **Store-only learner** = GDumb: a fresh network trained only on the store, at its best validation checkpoint,
  which also favours the baseline.
- **beyond_store** = head − max(retrieval-only, GDumb), at an equal number of stored items.
- **bytes-matched** = the store-only side additionally gets the learner's whole persistent state (all networks,
  float32, + DER logits) converted into extra stored items. Its accuracy is log-interpolated on the measured
  store-size curve.
- **Exact stats** = the lab's established exemplar-free comparator: exact all-data class means + pooled covariance
  (SLDA) or cosine NCM, in a fixed space (raw, random-net or frozen CLIP).

## 0. Answer to the question (discovery mode)

**Does a slow consolidated learner generalise beyond what its fast store holds?**

- **Yes, against retrieval and against a learner trained only on the store, whenever memory binds.** On inputs no
  store contains, at an equal number of stored items:
  - +0.24 ± 0.02 on CLIP at 0.5 % (3 seeds);
  - +0.13 on CIFAR at 2 %;
  - +0.26 on MNIST rotations at 2 %, with far unseen rotations 0.76 vs 0.47.
  - The gain shrinks as memory grows and is ≈ 0 when the store holds the whole stream.
- **Not against the strongest exemplar-free alternatives in a fixed feature space:**
  - exact all-data statistics on frozen CLIP (SLDA 0.769 vs SA-CLS 0.63-0.77);
  - the critic's random-2048 exact ridge head on CIFAR (0.404 vs ≤ 0.353).
  - At matched persistent bytes, the CLIP-tier advantage is −0.065 at 0.5 % and +0.01-0.03 at 2-10 %.
- **Only on MNIST rotations** does consolidation beat every comparator, including the random exact head:
  - +0.02 to +0.04 on trained rotations;
  - +0.08 to +0.11 on far unseen rotations;
  - with ~8× fewer bytes.
  - That regime has classes that are multimodal across transforms. Supported (discovery), 2 seeds.
- **Mechanism:** the slow EMA (McClelland's small learning rate) carries most of the gain (ER → ER+EMA +0.14 / +0.08
  / +0.06, 3/3 seeds). The stream anchor (E1) adds +0.002-0.016: too small, so it is discarded (FE-2).
- Anchor-transported all-data prototypes (E2) are the best exemplar-light read-out at binding memory. They are a
  component, not a winner.

## 1. CLIP tier — frozen CLIP ViT-B/32 features, MLP slow learner (3 seeds, mean ± sd)

Stream: split_cifar100, 8 tasks × 10 classes, 36,000 items; tasks 8-9 are held out.

| M (% of stream) | ER | ER+EMA | DER++ | CLS-ER | SA-CLS (E1) | best retrieval-only | GDumb | joint | exact SLDA (frozen CLIP, all data) |
|---|---|---|---|---|---|---|---|---|---|
| 180 (0.5 %) | 0.442 | 0.581 | 0.497 | 0.615 | **0.631 ± 0.010** | 0.395 | 0.331 | 0.770 | **0.769** |
| 720 (2 %) | 0.616 | 0.693 | 0.622 | 0.715 | **0.722 ± 0.007** | 0.596 | 0.571 | 0.770 | 0.769 |
| 3,600 (10 %) | 0.682 | 0.739 | 0.670 | 0.753 | **0.755 ± 0.008** | 0.677 | 0.720 | 0.770 | 0.769 |
| 36,000 (100 %, 2 seeds) | 0.721 | – | 0.665 | 0.768 | **0.769 ± 0.013** | 0.738 | 0.781 | 0.770 | 0.769 |

SA-CLS gap to each comparator:

| M | beyond_store (item-matched) | bytes-matched | vs exact SLDA |
|---|---|---|---|
| 180 | **+0.236 ± 0.016** | **−0.065 ± 0.005** | −0.138 |
| 720 | +0.127 ± 0.005 | +0.012 ± 0.003 | −0.047 |
| 3,600 | +0.035 ± 0.008 | +0.027 ± 0.013 | −0.014 |
| 36,000 | −0.012 | −0.012 | −0.004 |

Mechanism ladder (paired, 3 seeds):
- ER → ER+EMA (stable EMA used only at inference): **+0.139 / +0.077 / +0.056** at M = 180 / 720 / 3,600 (3 / 3
  seeds each).
- ER+EMA → CLS-ER (consistency to the more confident EMA): +0.034 / +0.022 / +0.014.
- CLS-ER → SA-CLS (stream anchor): **+0.016 / +0.007 / +0.002** (3/3, 3/3, 2/3 seeds positive).

Other measurements:
- Exact SLDA per seed: 0.769 / 0.777 / 0.762.
- Novel classes (20 never-trained classes), NCM in SA-CLS M=720 features vs raw CLIP features, 3 seeds:
  - 5-shot: 0.728 vs 0.698;
  - 50-shot: 0.781 vs 0.806.
  - So there is no consistent gain for unseen classes on top of CLIP.
- Plasticity: acquisition is lower for the EMA-based learners (0.73-0.81 vs ER 0.87-0.89), because the slow model
  lags. Final accuracy is still higher.

**Reading.**
- Against retrieval and store-only learners at an equal number of items, consolidation wins big when memory binds
  (+0.24 at 0.5 %).
- That advantage shrinks monotonically with M and is gone at M = N.
- At **matched persistent bytes** it is negative at 0.5 % (the three networks' state is worth 2,640 stored
  feature vectors) and only +0.01-0.03 at 2-10 %.
- Every slow learner stays below the exact all-data statistics learner on the frozen encoder (SLDA, no exemplars,
  joint-equivalent).
- In a strong fixed feature space, "intelligence beyond retrieval" is better obtained from exact sufficient
  statistics than from a consolidated network.

## 2. CIFAR-100 pixels, small CNN learned from scratch (seed 0)

Stream: the same split_cifar100 stream. CNN: 643k parameters, 3 epochs per task.
- Joint training reaches only 0.317, so this learner is weak.
- The critic's mono-joint, trained longer, reaches 0.459.

| M | ER | ER+EMA | DER++ | CLS-ER | SA-CLS | best retrieval-only | GDumb | beyond_store (best learner) | bytes-matched |
|---|---|---|---|---|---|---|---|---|---|
| 180 (0.5 %) | 0.116 | – | 0.115 | 0.166 | **0.175** | 0.070 | 0.064 | +0.105 | **−0.028** |
| 720 (2 %) | 0.165 | 0.231 | 0.174 | 0.234 | **0.242** | 0.094 | 0.115 | +0.127 | +0.027 |
| 3,600 (10 %) | 0.274 | – | 0.217 | **0.333** | 0.331 | 0.128 | 0.223 | +0.110 | **+0.084** |
| 36,000 (100 %) | 0.270 | – | – | – | **0.353** | 0.224 | 0.338 | +0.014 (EMA effect) | +0.014 |

**The coordinator-required control** (critic K-RD, F-K-3): random features declared at t = 0 + an exact cumulative
ridge head (λ = n/1000). It is archive-free and joint-equivalent. It runs on the same stream; `randfeat_baseline.py`,
`res/exact/cifar_randfeat_s0.json`.

| fixed space | ridge head | SLDA | full-data NCM | kNN5 over store M = 180 / 720 / 3,600 / 36,000 | novel 5-shot NCM | head state |
|---|---|---|---|---|---|---|
| 8 random conv families, **2,048-d** (critic's construction, scales fixed on task 0) | **0.404** (critic: 0.4038) | 0.392 | 0.115 | 0.062 / 0.091 / 0.130 / 0.241 | 0.211 | 17.6 MB |
| random copy of our CNN, **256-d = equal width** | 0.164 | 0.230 | 0.132 | 0.064 / 0.087 / 0.128 / 0.224 | 0.201 | 0.26 MB |

Store-equivalent size (the store at which store-only accuracy reaches the learner's accuracy):
- SA-CLS at M = 720 ≈ 5,300 items;
- CLS-ER at M = 3,600 ≈ 32,600 items, i.e. **≈ the whole stream**.

Within this tier, consolidation at 10 % memory is worth the full archive.

Reading:
- **Equal width (256-d):** every CLS learner at M ≥ 720 beats the random exact head (CLS-ER M=3,600: 0.333 vs SLDA
  0.230 / ridge 0.164).
- **The 2,048-d random dictionary beats every slow learner** (0.404 vs best 0.333), at a comparable persistent
  state:
  - CLS-ER at M = 3,600 holds 7.7 MB of networks + 11.1 MB of images;
  - the ridge head holds 17.6 MB.
  - **In this tier, H-D1 is refuted against the strongest archive-free baseline.** The consolidated learner beats
    retrieval and store-only learners, not exact statistics over a wide random dictionary.
- The slow learners' only remaining advantage here is **representation transfer to never-trained classes**:
  - 5-shot NCM: CLS-ER 0.354 / SA-CLS 0.343 vs random-2048 0.211, raw pixels 0.182, GDumb-3,600 0.310;
  - joint: 0.350.
  - Forward transfer to later tasks is positive (task-IL acquisition vs a fresh learner: +0.08 ER, +0.12 CLS-ER).
- Mechanism ladder (M = 720): ER 0.165 → ER+EMA 0.231 (+0.066) → CLS-ER 0.234 → SA-CLS 0.242. Again the EMA
  carries most of the gain.
- The EMA learners at M = 3,600 (0.333) exceed our joint run (0.317), which has no EMA. Our joint reference is
  therefore not an upper bound for EMA learners.

## 3. MNIST rotations, domain-incremental (seed 0; seed 1 at M = 400)

Stream: `mnist_shift(seed, 20, 'rot', 1000)`, 20,000 images. CNN: 421k parameters.

"Unseen" means 500 validation images rotated to 36 grid angles:
- unseen = ≥ 5° from every trained angle;
- far = ≥ 15° from every trained angle.

| M | ER | DER++ | CLS-ER | best retrieval-only | GDumb | random-2048 exact ridge (no store) | joint |
|---|---|---|---|---|---|---|---|
| 100 (0.5 %) | 0.784 | 0.853 | **0.864** | 0.412 | 0.398 | **0.867** | 0.934 |
| 400 (2 %), s0 | 0.856 | **0.906** | 0.893 | 0.598 | 0.641 | 0.867 | 0.934 |
| 400 (2 %), s1 | 0.845 | **0.898** | 0.883 | 0.569 | 0.619 | 0.877 | – |
| 2,000 (10 %) | 0.901 | **0.925** | 0.916 | 0.762 | 0.842 | 0.867 | 0.934 |
| 20,000 (100 %) | – | 0.931 | – | 0.901 | **0.933** | 0.867 | 0.934 |

Bytes-matched beyond_store for DER++ (seed 0): +0.006 / +0.051 / +0.045 at M = 100 / 400 / 2,000; −0.002 at
M = N. For CLS-ER, which carries three networks: −0.025 / +0.002 / +0.017.

At M = N, **retrieval-enabled** inference is the best system of all: kNN5 over the full store in DER++'s learned
features reaches 0.946, above its head (0.931), GDumb / joint (0.933) and kNN on raw pixels (0.901). Learned
representation plus retrieval beats either alone when everything is stored.

Unseen and far rotations (retrieval-disabled head vs the comparators):

| M | DER++ unseen / far | kNN-raw far | GDumb far | random-2048 ridge unseen / far | joint unseen / far |
|---|---|---|---|---|---|
| 100 | 0.748 / 0.699 | 0.276 | 0.268 | 0.737 / 0.652 | 0.886 / 0.845 |
| 400 s0 | **0.815 / 0.760** | 0.410 | 0.468 | 0.737 / 0.652 | 0.886 / 0.845 |
| 400 s1 | **0.810 / 0.671** | 0.423 | 0.469 | 0.756 / 0.592 | – |
| 2,000 | **0.870 / 0.837** | 0.548 | 0.683 | 0.737 / 0.652 | 0.886 / 0.845 |

Other comparators and measurements:
- Exact all-data sub-class (digit × task) SLDA: 0.774 (random-net space) / 0.761 (raw).
- The equal-width 128-d random-net ridge is far below: 0.52 / 0.51.
- Retrieval-enabled inference (kNN5 over the store in the learner's features) is below the head at every M: DER++
  0.643 / 0.862 / 0.917.
- Forward transfer: acquisition vs a fresh learner +0.03 to +0.08. Zero-shot accuracy on the next, unseen rotation
  is 0.64-0.71.

Reading:
- This is the **only tier where a consolidated learner beats every comparator**, including the wide random exact
  head:
  - DER++ at M = 400: +0.039 / +0.021 (s0 / s1);
  - on far unseen rotations: +0.108 / +0.079;
  - with ≈ 2.2 MB of persistent state vs 16.8 MB for the random head.
- At M = 100 it only ties the random head.
- The advantage is largest exactly where the brief asked: on transforms that no store contains.
- Effects are modest and rest on 2 seeds, so they are **supported (discovery)**.

## 4. Fast statistics + slow features (PROPOSAL E2 / E2b), measured inside the same runs

All read-outs use the same final slow model. The candidates:
- **stale**: all-data class means computed at acquisition, never refreshed.
- **transported**: stale means moved by the mean drift of the class's still-stored anchors (E2).
- **LDA-stale / LDA-transported**: all-data means + pooled scatter accumulated at acquisition (E2b).
- **store-NCM**: class means of the store in the current features. This is retrieval-enabled inference.

CLIP tier, mean of seeds 1-2 (E2b exists only in runs started after 05:50):

| M | learner | head | stale | **transported** | LDA-stale | LDA-transported | store-NCM |
|---|---|---|---|---|---|---|---|
| 180 | ER | 0.448 | 0.441 | **0.589** | 0.136 | 0.501 | 0.490 |
| 180 | DER++ | 0.497 | 0.486 | **0.606** | 0.252 | 0.507 | 0.559 |
| 180 | SA-CLS | **0.625** | 0.405 | 0.604 | 0.161 | 0.516 | 0.517 |
| 720 | DER++ | 0.638 | 0.590 | **0.732** | 0.333 | 0.709 | 0.713 |
| 3,600 | DER++ | 0.689 | 0.626 | 0.749 | 0.374 | **0.758** | 0.747 |
| 3,600 | ft (no replay) | 0.118 | 0.139 | 0.600 | 0.118 | **0.661** | 0.590 |
| 36,000 | DER++ | 0.703 | 0.621 | 0.768 | 0.363 | **0.781** | 0.768 |

CIFAR pixels (seed 0):

| learner | head | stale | transported | LDA-stale | LDA-transported | store-NCM |
|---|---|---|---|---|---|---|
| DER++, M = 3,600 | 0.217 | 0.198 | **0.319** | – | – | 0.303 |
| CLS-ER, M = 3,600 | **0.333** | 0.204 | 0.295 | – | – | 0.284 |
| ER+EMA, M = 720 | **0.231** | 0.198 | 0.232 | 0.131 | 0.217 | 0.183 |

Reading (H-D5):
- **Supported (discovery) as a read-out.** Transporting all-data prototypes by stored anchors beats stale prototypes
  in every case (+0.03 to +0.46) and matches or beats store-only NCM in every case (+0.00 to +0.10, largest at
  binding memory).
- It beats the head of non-EMA learners. A slow EMA head is about as good.
- The LDA version needs enough anchors: worse than NCM at M = 180, better at ≥ 3,600.
- Even transported, the slow learner's features stay below exact SLDA on the frozen CLIP features (0.769) except at
  generous memory (0.781).
- In CIFAR-pixels, DER++'s transported prototypes (0.319) also stay below the random-2048 exact head (0.404).
- E2 is a useful component, not a winner.

## 5. Caveats (read before citing any number)

- **Seeds.** CLIP has 3 seeds. CIFAR and MNIST are mostly seed 0 (MNIST M = 400 also seed 1). Every claim is
  discovery-mode.
- **Weak CIFAR learner.** The CIFAR CNN gets only 3 epochs per task: joint 0.317, while the critic's longer-trained
  mono-joint reaches 0.459. A better-trained slow learner could close part of the gap to the random-2048 head (0.404).
  That is the open question behind the recommended next experiment.
- **Joint references.** Our joint runs have no EMA, so EMA learners can exceed them (CIFAR M = 3,600: 0.333 vs 0.317).
- **GDumb recipe.** GDumb uses our optimiser (constant-LR SGD, no CutMix / SGDR), with its best validation checkpoint
  reported.
- **Retrieval-only comparator.** It is the best of 6 kNN / NCM variants, chosen on validation. Both choices favour
  the baselines.
- **Bytes-matching.** Every network is counted as float32. All three CLS networks are counted (working + plastic +
  stable EMA). DER logits are counted at 400 B per item even for MNIST. All of this is conservative against the
  learners. Store sizes between measured points are log-interpolated.
- **Partial coverage.** E2b (transported LDA) exists only in runs started after 05:50 (CLIP seeds 1-2 and later
  CIFAR / MNIST runs). E2 (transported NCM) exists in runs started after ~05:25.
- **Unseen-angle grid.** It uses 500 validation images per angle.
- **Store insertion.** The stream learners insert each stream batch every epoch, so a binding store can hold
  duplicates. Generous runs (`ins1`) insert in the first epoch only, so M = N holds every stream item exactly once.
- **External inputs.** The CLIP features are R8's cache (official train rows only; validation rows mapped through
  `dni/lab/data.py`'s hold-out; labels cross-checked against `split_cifar100`). The random-2048 families use Team
  RD's `rdlib.Family` read-only, with the critic's seeds; scales are fixed on task-0 data (0.404 vs the critic's
  0.4038).
