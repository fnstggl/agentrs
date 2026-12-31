# Bounded search readback

From the evidence directory run with one numerical thread.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m unittest marking.review.test_search_read
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m marking.review.search_read
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m marking.review.search_read archive
```

The second command uses the local weight-only NPZ snapshots in
`work/.cache/marking/learn`, checks their training record hashes and
repeats all 576 full neural score arrays with the independent forward
reader. The last command works from published records, taking the
neural nominations and estimates as inputs after checking model IDs,
site counts, diversity where required and ascending finite estimates.
Only the snapshot run tests the complete score digests and neural choice
against unselected sites. Both use the independent readers
`mark_math`, `deploy_read`, `purchase_check` and `learn_read`.
The archive hashes in the result cover decompressed canonical records.

## Coverage

* Reconstruct 160 prefixes and their features. Generate all covering
  parents by separate intersections of positive witnesses. Reconstruct
  each fixed order and every site-specific loss vector using a byte table
  for old latch states. Verify monotonicity, unedited fallback, tie
  counts, selected bindings and reset seals. The logged `future` digest
  commits to the current prefix loss vector. It contains no future error.
* The 16,263 nominations account for 197,888,184 nontrivial factor trials
  including shared and repeated sites. A no-change option is considered
  separately. The checker reuses computed results on duplicate sites.
  No practice returns, later responses or goals are required for fitting.
* Rebuild all 2,560 syntax trees, compact instructions and expanded D01
  byte hashes. Test every combination of up to two memory bits and 4,096
  possible lines against a separate recurrence. Replay 3,840 endpoint
  grades, including the original graph with sign refitted on 32 and
  rebuilding from scratch on 32. Verify matched node, cell and unit counts,
  unchanged sham predictions and byte restoration. Check 480 product
  searches for equivalence or the first shortest distinguishing input,
  on the primary, cut and restored graphs at each fit.
* Recompute price arithmetic, signed calibration and eligibility.
  No head changed on refitting and no charge exceeded the recorded limits.
  Model loading is only present within the total. Its implied time must
  be nonnegative and agree for shared loads. Timings, process isolation,
  the historical order of calls and absence of unrecorded access cannot
  be authenticated by this readback. Acquisition policy and optimization
  are separate audits.

## Interpretation

The summary's `initial`, `frozen` and `cold` refer to fit/grade budgets
16/16, 16/32 and 32/32. The final four grade fields count installations
with a reference site nominated, an exact reference spelling selected,
a site admitting zero prefix errors with some factor, and an added memory
factor. The first three are unavailable on cut, sham and restore and
encoded as zero there. A reference site is a syntactic match to a stated
spelling. Other programs can be behaviorally identical. The `primary`
section reports the actual all-input equivalence counts.

Across the 16 dynamic cases per buyer, the 1,000-task model attained
all-input equivalence on 0 Uniform and 4 Ent at 16, rising to 7 and 14
with fresh fitting at 32. In Uniform Sequence at 16, none of its
nominations included the reference binding site. A cut improved mean
accuracy there from .84294 to .85701. On Ent Concurrent at 16 the fixed
balanced ordering had .98287 versus .92891 for the learned ordering.
These observations do not establish an advantage from learning.

`paid_later` is a retrospective check only. For each site nominated
by a neural score at 16, pick its prefix-optimal factor and count errors
on the 128 ordinary later paid ticks with the opening polarity held.
Also refit using the smaller practice inventory of 288 stateless factors
and no change. Means weight nominations, including multiple sites from
one case. For the primary model, in Sequence and Concurrent order, the
mean estimated vs measured error counts were 9.86 vs 13.57 and 11.02
vs 14.59 for Uniform, 12.02 vs 13.89 and 11.39 vs 13.57 for Ent.
These are conditional on nomination. Deployment permits extra memory,
the underlying task differs from practice, and Ent selects future orders
adaptively. Thus the discrepancy is a transfer diagnostic with correlated
samples. It cannot establish calibration on training tasks.
