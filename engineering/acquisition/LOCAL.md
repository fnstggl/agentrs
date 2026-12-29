# Exceptions to a learned relationship

Twelve independent streams with 32 fresh tasks each per condition. Every task has 48 unseen questions. Lower log loss in nats is better. Ties for highest probability share accuracy credit. Means weight each stream equally. Intervals are paired descriptive 95% t intervals across streams. These are exploratory comparisons.

Frozen shares all predictions inside each learned group. Fresh treats all 25 input combinations separately. Global averages those two models using their likelihoods. Local allows a persistent exception for each combination and averages over five possible rates. Practised uses the same local model plus 16 extra practice tasks of 16 observations each to learn which rates to expect within the condition. Its starting boundary is supplied. No evaluation labels update that prior. Fixed rows hold the redraw probability at 0.125, 0.375 or 0.750. A redraw can return the old answer.

All conditions reuse the same initial 64 problems of 32 observations each per stream. In partial, four cell assignments change groups in each problem. The new group may have the same name on that problem. Replaced permutes all cells afresh on each task. The host keeps the pair, queries, response recoding, and corruption draws matched across conditions.

Combined CPU seconds across methods were 35.92 for the first study and 35.66 for the same draws with fixed controls. Primary predictions and accuracy matched across runs to 1e-9 on the stream averages. The repeat supplies secondary controls and adds no independent data. All arms share computations. No per-method speed comparison.

## intact

| Method | 0 | 1 | 2 | 4 | 8 | 16 | 32 | Accuracy at 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| frozen | 1.3863 | 1.3605 | 1.3385 | 1.2918 | 1.0050 | 0.2992 | 0.1203 | 0.8784 |
| fresh | 1.3863 | 1.3713 | 1.3584 | 1.3350 | 1.2774 | 0.9490 | 0.4842 | 0.5906 |
| global | 1.3863 | 1.3628 | 1.3428 | 1.3018 | 1.0670 | 0.3203 | 0.1216 | 0.8739 |
| local | 1.3863 | 1.3634 | 1.3440 | 1.3047 | 1.0967 | 0.3442 | 0.1334 | 0.8748 |
| practised | 1.3863 | 1.3605 | 1.3385 | 1.2918 | 1.0050 | 0.2992 | 0.1203 | 0.8780 |
| fixed_125 | 1.3863 | 1.3609 | 1.3393 | 1.2946 | 1.0446 | 0.3579 | 0.1601 | 0.8749 |
| fixed_375 | 1.3863 | 1.3641 | 1.3452 | 1.3085 | 1.1567 | 0.5293 | 0.2450 | 0.8604 |
| fixed_750 | 1.3863 | 1.3699 | 1.3557 | 1.3297 | 1.2594 | 0.8621 | 0.4194 | 0.7451 |

Paired reduction in loss at 16 observations

- local over global -0.0239 [-0.0279, -0.0200]
- local over fresh +0.6048 [+0.5705, +0.6391]
- local over frozen -0.0451 [-0.0579, -0.0322]
- practised over local +0.0450 [+0.0322, +0.0579]
- practised over fresh +0.6498 [+0.6114, +0.6883]
- local over fixed_125 +0.0137 [+0.0073, +0.0201]
- local over fixed_375 +0.1851 [+0.1742, +0.1959]
- local over fixed_750 +0.5179 [+0.4867, +0.5492]

## partial

| Method | 0 | 1 | 2 | 4 | 8 | 16 | 32 | Accuracy at 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| frozen | 1.3863 | 1.3669 | 1.3446 | 1.3090 | 1.2817 | 1.0260 | 0.7588 | 0.6970 |
| fresh | 1.3863 | 1.3733 | 1.3597 | 1.3354 | 1.2756 | 0.9464 | 0.4853 | 0.5927 |
| global | 1.3863 | 1.3671 | 1.3469 | 1.3104 | 1.2005 | 0.8471 | 0.5178 | 0.7104 |
| local | 1.3863 | 1.3675 | 1.3478 | 1.3119 | 1.1955 | 0.7308 | 0.3448 | 0.7426 |
| practised | 1.3863 | 1.3663 | 1.3451 | 1.3077 | 1.1911 | 0.6849 | 0.3241 | 0.7488 |
| fixed_125 | 1.3863 | 1.3663 | 1.3444 | 1.3065 | 1.1871 | 0.6809 | 0.3227 | 0.7490 |
| fixed_375 | 1.3863 | 1.3679 | 1.3487 | 1.3141 | 1.2066 | 0.7151 | 0.3429 | 0.7427 |
| fixed_750 | 1.3863 | 1.3722 | 1.3575 | 1.3309 | 1.2626 | 0.8926 | 0.4469 | 0.6881 |

Paired reduction in loss at 16 observations

- local over global +0.1163 [+0.0993, +0.1333]
- local over fresh +0.2156 [+0.1929, +0.2384]
- local over frozen +0.2952 [+0.2413, +0.3491]
- practised over local +0.0459 [+0.0324, +0.0595]
- practised over fresh +0.2615 [+0.2350, +0.2881]
- local over fixed_125 -0.0499 [-0.0598, -0.0400]
- local over fixed_375 -0.0157 [-0.0303, -0.0010]
- local over fixed_750 +0.1618 [+0.1391, +0.1845]

## replaced

| Method | 0 | 1 | 2 | 4 | 8 | 16 | 32 | Accuracy at 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| frozen | 1.3863 | 1.3639 | 1.3500 | 1.3327 | 1.5194 | 1.9028 | 1.9288 | 0.4331 |
| fresh | 1.3863 | 1.3723 | 1.3591 | 1.3330 | 1.2699 | 0.9392 | 0.4821 | 0.5916 |
| global | 1.3863 | 1.3651 | 1.3489 | 1.3202 | 1.2998 | 0.9918 | 0.4834 | 0.5799 |
| local | 1.3863 | 1.3656 | 1.3495 | 1.3197 | 1.2783 | 0.9647 | 0.4855 | 0.5797 |
| practised | 1.3863 | 1.3702 | 1.3562 | 1.3283 | 1.2648 | 0.9334 | 0.4811 | 0.5919 |
| fixed_125 | 1.3863 | 1.3638 | 1.3482 | 1.3222 | 1.3262 | 1.1730 | 0.6129 | 0.5457 |
| fixed_375 | 1.3863 | 1.3661 | 1.3501 | 1.3197 | 1.2641 | 0.9620 | 0.5007 | 0.5814 |
| fixed_750 | 1.3863 | 1.3710 | 1.3571 | 1.3297 | 1.2651 | 0.9305 | 0.4781 | 0.5955 |

Paired reduction in loss at 16 observations

- local over global +0.0271 [+0.0209, +0.0332]
- local over fresh -0.0255 [-0.0504, -0.0007]
- local over frozen +0.9381 [+0.8498, +1.0264]
- practised over local +0.0313 [+0.0103, +0.0523]
- practised over fresh +0.0058 [-0.0004, +0.0120]
- local over fixed_125 +0.2083 [+0.1635, +0.2530]
- local over fixed_375 -0.0028 [-0.0084, +0.0029]
- local over fixed_750 -0.0342 [-0.0551, -0.0134]

