# Independent training reconstruction

From evidence with local practice caches and checkpoints, Python 3.12,
one BLAS and Torch thread and pipefail, run

```sh
python morphism/review/training_review.py | cmp - morphism/review/training_review.json
python morphism/review/support_review.py | cmp - morphism/review/support_review.json
python morphism/review/test_training_review.py
```

The first command uses about 100 CPU seconds here. Fresh training on
a clean checkout can reproduce the required caches with
`python -m morphism.teach 10000 0 1 2 3 4 5 6 7`. Local checkpoint
and sidecar metadata must agree exactly. Archive comparison excludes
only elapsed timings and peak memory. Reproducing outputs has no bearing
on the reliability of these historical timing measurements.

## Coverage

Separate generator, transition, measurement, edit, feature and training
code. No imports from the campaign. All 80,000 training episode streams,
including their future utility purchases, match each archived block hash.
Group 0 was rebuilt from raw practice through both edit depths, including
90,908 first choices, utility targets, 32-dimensional features and
slate lengths. The same full regeneration was applied to all 2,048
validation episodes. Every regenerated array matched exactly. The other
70,000 training episodes use the original feature and return arrays,
checked against their archived digests. They receive an independent
episode reconstruction and optimizer replay but no second reconstruction
of their candidate arrays.

All 96 checkpoints match in model tensors, optimizer state,
source and parameter digests, validation sums, finite differences,
minibatch count, mean training losses and mean gradient norms. The
reader trains straight through block boundaries. Starting again at
1,000 with only the saved parameters and AdamW state also reproduces
the final checkpoint for all three modes in group 0. Five tests check
future-answer changes, corrupted practice arrays, sibling rotation,
optimizer corruption and shared-context isolation within a batch.

## Practice results

Each return below is the percentage-point change in terminal success
relative to the initial graph after refitting. The chosen first edit
is followed by the specified conflict-minimizing continuation. The
table includes 325 empty validation slates as zero benefit in the
2,048-episode denominator. The original logged sums and the conditional
1,723-episode means are recoverable separately. Empty cases include
37 copies and 21 redirects. Every eligible slate has a forced first
choice in validation. The next step can keep the first graph.

| Prior episodes per group | Delayed | Immediate | Rotated |
|---:|---:|---:|---:|
| 0 | 6.3724 | 6.3724 | 6.3724 |
| 100 | 12.4880 | 11.6772 | 5.8967 |
| 1,000 | 13.7837 | 13.4298 | −3.2299 |
| 10,000 | 14.2313 | 14.2366 | −2.8446 |

At 10,000 the delayed controller improves over immediate in two of
eight groups. Forty-two of its selected continuations have negative
return despite at least one nonnegative choice in each of those
slates. The aggregate is a development diagnostic. The deployed search
uses additional prioritization and may choose no edit.

## Which inputs carry training information?

The unique training collection contains 1,920,000 evidence words and
2,560,000 utility words, 34,560,000 commands and 39,040,000 observed
lamps. There are 12,350 empty episodes, 723,807 first-edit rows and
4,180,856 continuations. Continuations change 366,709 targets but do not
supply feature vectors to the optimizer. Across the entire training set
three zero-based coordinates are constant.

| Index | Definition | Value |
|---:|---|---:|
| 3 | Source is the newly allocated state | 0 |
| 30 | Log-transformed number of edited bindings | log(2)/4 |
| 31 | Parent already contains a new state | 0 |

The first-layer AdamW second moments on columns 3 and 31 are exactly
zero on all 24 trained trajectories. Changing either weight column
arbitrarily has no effect on any training prediction. The constant
column's effect can be absorbed into the first affine bias. Later
bindings in newly created states therefore require extrapolation in
these directions. The test supplies an artificial change to illustrate
this freedom. Its effect on actual task quality is unmeasured here.
Neither a causal deployment conclusion nor a gate approval follows.
