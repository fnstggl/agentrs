# Independent internal audit of paired release schedules

Use Python 3.12, NumPy 2.5.4, the training PyTorch build, one BLAS
thread and pipefail from evidence/. Run the following with the earlier
review modules installed alongside these files.

```sh
python -m rheology.review.twins | cmp - rheology/review/twins.json
python -m rheology.review.late_check --public | cmp - rheology/review/late_result.json
python -m rheology.review.test_late --public
```

Omit --public locally to load hash-checked training checkpoints. All
64 recipients were checked locally, including the exact archive hash.
I also regenerated the first group's training weights from public data
and checked its first record. I did not repeat all eight training runs.
The bounds, checkpoint replay and local tests took about four, 17 and
eight CPU seconds, respectively. Public regeneration of the first
group took about 33 CPU seconds. All 12 planted corruptions failed.

## How much can the paid prefix reveal?

Give an oracle both candidate laws and the group, but hide one fair
coin determining the true law. For each goal the tolerance intervals
intersect exactly when the two readings differ by at most 40. If d of
128 goals have disjoint intervals, any predictor shared across the
pair gets at most 256 − d correct calls across both twins. This is
attainable without a model restriction by picking a common acceptable
reading on overlaps and splitting conflicts. The best deterministic
worst-twin score is 128 − ceil(d/2). Random assignment halves the
expected losses for each twin. There is no such bound for one named
world considered in isolation.

The virgin steps erase all information about unloading slack. From a
reset each positive response depends only on the rising threshold.
The first distinguishing reply identifies the twin to this oracle.
The true graph is expressible and reaches perfect tolerance. A learner
without the two laws need not reach that ceiling.

| Practice group | Snap conflicts | Slide conflicts | First snap late / early | First slide late / early |
|---|---:|---:|---:|---:|
| 20 | 78 | 95 | 19 / 6 | 17 / 4 |
| 21 | 76 | 95 | 19 / 6 | 17 / 4 |
| 22 | 74 | 44 | 19 / 6 | 17 / 4 |
| 23 | 56 | 63 | 18 / 6 | 17 / 4 |
| 24 | 67 | 94 | 18 / 6 | 17 / 4 |
| 25 | 67 | 4 | 18 / 6 | 17 / 4 |
| 26 | 56 | 81 | 18 / 6 | 17 / 4 |
| 27 | 63 | 98 | 18 / 8 | 17 / 4 |

Across eight paired groups the empirical late ceilings at 16 are
1,511/2,048 snap and 1,474/2,048 slide. Both early ceilings are 2,048.
After the late replies even frozen structures get a fresh calibrated
head, so the earlier bound ceases to apply. twins.json records one
explicit conflicting goal and the first separating test per pair.

For the population of independent uniform commands I count the exact
joint switch state frequencies after 10 and 14 commands. For slides I
enumerate all 75³ terminal triples. Starting each displacement between
zero and its full-scale maximum encloses any previous state. Monotonic
clamping propagates these intervals and preserves the order of each
reflected pair. Their spread can never exceed three times the slack
difference since clamping is nonexpansive in the joint maximum norm
of prior state and bounds. A suffix that forces rounded ranges more
than 40 apart or raw responses more than 41 apart guarantees conflict.
This gives a lower bound on population conflict and therefore an upper
bound on accuracy. Exact ratios are stored before conversion to floats.

## Deployment replay

The review checks paid schedules, both readings and their first
difference, every neural conditioning hash, coefficient selection,
fresh heads on actual paid data, serialized graph hashes, predictions,
steps, tolerance counts and absolute errors. It uses the separate
training and pilot review modules. Binary traversal is excluded because
I authored it. The original integer arm is checked only as deployed,
including arithmetic on reported work, without certifying search.
The host reference and population witnesses use privileged knowledge.

| Schedule | Conditional at 16 | Frozen refit at 32 | Revised at 32 | Pooled at 32 | Mutated at 32 |
|---|---:|---:|---:|---:|---:|
| Snap late | 614 | 512 | 951 | 1,005 | 249 |
| Snap early | 587 | 544 | 950 | 1,004 | 278 |
| Slide late | 885 | 942 | 2,028 | 2,038 | 276 |
| Slide early | 1,976 | 1,980 | 2,027 | 2,038 | 255 |

Complementing just the last eight replies during selection changed
the graph hash and final predictions in every case. Replay, repeated
anchors and suppression also changed the selected graph relative to
the 32-row fit in every case. All heads used the same unaltered 32
observations. Interleaving helped slide under this learner, while
snap selection lost 27 hits despite gaining distinguishing information.
The conditional revision trails fresh pooling in all four strata.
The twin cohort cost 28,672 interaction units over repeated paired
schedules. No timing or memory certification, independent approval
or confirmation follows from this diagnostic.
