# Register loss attribution audit

From the evidence directory run the portable replay and fixtures. The third command additionally checks every neural manipulation from final local checkpoint tensors. Both replays give the same summary.

```sh
python -B strata/review/test_isolate_check.py
python -B strata/review/isolate_check.py | cmp - strata/review/isolate_check.json
python -B strata/review/isolate_check.py strata/.cache | cmp - strata/review/isolate_check.json
```

This post hoc check reuses the [independent deployment reader](deployed.md), retained particle banks and pilot archives. It recomputes the projected emission tables, threshold assignments, all effects, D01 hashes, grades and 24 summary cells. The local pass separately reproduced every compiler input intervention from fingerprinted tensor snapshots, including independent draws conditional on recovery for distinct sites, inert padding, duplication and permutation. No fitting of particle banks or neural weights was repeated.

All 4,032 grades matched, including original reloads. The archived batches charged 910 program executions over 44,728,320 token steps. The review evaluated 544 unique plans within groups. These checks cover numerical work counts. They do not certify time, isolation or historical chronology.

## Where the loss arose

The entries below are consecutive changes in exact hits across 24 recovery paths, each with 512 words per stream. The first step replaces learned emissions by the least-squares projection onto the learned classes. The second uses the conventional clustered partition with up to eight states. The third restores the dense table of expected increments.

| Rows and stream | Learned hits | Refit gain | Cluster beyond refit | Dense beyond cluster |
| --- | ---: | ---: | ---: | ---: |
| 16 uniform | 4,488 | 2,006 | 1,361 | 47 |
| 16 structured | 3,756 | 1,505 | 2,290 | 284 |
| 32 uniform | 7,148 | 3,846 | 101 | 0 |
| 32 structured | 5,026 | 5,776 | 369 | 0 |

For each nonreset class, the average conditional increment minimizes squared deviation over all its rows and each next token. Round to the nearest representable tick and preserve the reset row. Equal rows can then merge. One recovery refit at 16 merged a pair of classes. On dose the refit removed all loss relative to dense, gaining 342 uniform hits at 16 and 853 at 32.

The reader also measures mean squared deviation from the unrounded bank prediction over all 192² ordered nonblank token pairs. For recovery at 16, the three successive steps removed 42.7%, 55.7% and 1.6% of the learned excess above dense. At 32 the shares were 86.7%, 13.3% and 0%. This objective describes local emission accuracy. Exact integrated counts involve accumulated error and rounding.

Clustering changes both the assignment and the number of used states. Restricting to paths where learned, refit and threshold each used two states including reset gives a narrower descriptive comparison. Threshold versus refit recovered 479 additional uniform and 628 additional structured hits on 12 such paths at 16. At 32 it recovered 64 and 193 respectively on 19 paths. These are selected subsets of the same eight groups, and the gains depend on intervention order.

## Input sensitivity

All doubled and permuted plans matched the original bytes. Inert padding changed held predictions in every recovery fit and the deployed partition in 33 of 48. It reduced uniform recovery hits from 4,488 to 2,997 at 16 and from 7,148 to 3,532 at 32. Diagonal-only input retains a mode cue but removes off-diagonal suppression and alters average message magnitudes. Replacing distinct-site correlations with conditional independence changed predictions on 13 of 48 recovery fits. The latter is a sensitivity test. In a concentrated bank the intervention can already be identical to the original input. These pilot observations cannot establish invariance or training generalization.
