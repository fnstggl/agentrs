# Aggregate panel replay

From the evidence directory, with the acquisition and pilot records
under the supplied folder, run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest aggregate.review.test_panel
python -B -m aggregate.review.panel aggregate/.cache | cmp - aggregate/review/panel.json
```

This internal reader covers all five public schedules. Its author
also designed the blind and paired fixed controls. Replaying a design
checks its implementation. It does not independently select an
objective, establish future performance or approve a scientific gate.

## Scope

* Regenerate the 16 wiring draws and orientations, the shared controls,
  all scored journeys and the proxy words from their specified seeds.
  One implementation updates each stored bit chronologically. A second
  evaluates all terms from the mask present at the last enable.
* Regenerate the blind design by Gram solves and the paired design
  from the balanced contrast rows. Check the uniform and adaptive
  pools. Replay every adaptive choice from its strict paid prefix
  using Cholesky whitening, finite-population covariance and a centered
  mixture variance calculation. Verify every pre-answer action hash,
  forecast, selected index, runner-up and acquired reply. At 11 of
  4,480 adaptive decisions the independent arithmetic chose a different
  maximizer within 1e−9 of the recorded gain. The submitted
  `lab.mixture.Forecast` resolved these ties in the archived order.
  No other decisions required that implementation.
* Recompute the two posterior beliefs and all proxy feature choices
  per tape. Recover constrained ridge weights via a Lagrange multiplier
  system, check each archived head to 1e−9, and reproduce every prediction,
  count of correct answers, absolute error sum and training match count.
  Use the same graph from the 16-run commitment for both head fits.
  Verify the fresh 32-run graph separately. The unrestricted forecast
  is re-evaluated at both budgets.
* Generate canonical D01 bytes independently from each term list using
  interned node references, full 4,096-entry sensor payloads, delayed
  writes and ordered bit packing. Check every digest and serialized
  length. Scores use an independent direct execution of the term
  semantics. A unit test compares the separate encoder to the public
  emitter. This does not instrument the original VM execution.
* Check the sparse solver's public inputs, chosen terms, law and
  squared loss. Re-enumerate the plain histogram search and canonical
  prior ranking. Verify static exclusions, Gaussian scores, eligible
  signatures and indexed pair counts, declared caps, simulation bills
  and arithmetic of the work counters. The native search paths, its
  candidate bank and its final within-law ranking are accepted from
  the submission. The reader does not certify global optimality or
  independently recount all internal iterations.
* Recreate [report.json](../report.json) byte for byte, including
  rounded sums of recorded CPU times. The output digest covers the
  canonical payload without the file's final newline. Timings are
  checked for positivity and summed, with no speed comparison. Of 40
  references in the source keys, 39 match directly. The fixed schedule
  key matches the current `aggregate/count_design.py` plus one additional
  trailing newline. Its actual question sequence agrees. Hash and
  deterministic replay demonstrate consistency with the stated ordering,
  without providing a timestamp or proving isolation of the original run.

## What the evidence separates

Across 400 tapes the charged totals are 12,800 resets and scalar replies,
614,400 switch settings and 51,200 press steps. There were no repeated
complete words within a tape. There are 4,160 committed graph records,
6,240 scored graph and refit combinations and 960 sparse receipts. Keep
and invert use one installation, so repeated controls add no independent
mechanism evidence.

In [panel.json](panel.json), each hits vector gives 16, frozen 32, then
fresh 32, each out of 4,096. Wins and ties compare successive columns
over 16 matched groups. The two budget vectors give counts of groups
with observed disagreement at equal final masks, correct hard-law
selection, and zero hard raw loss. `beats_integrated` counts strictly
higher hard accuracy than integrated in each phase.

Every structural tape at 16 has zero raw hard loss and the correct law.
The evidence can still leave the wrong individual terms in place.
With integrated buying, updating only the head changes select from
1,129 to 1,115 hits and store from 1,265 to 1,279. A fresh search on
the same 32 rows gives 2,900 and 1,599 respectively. Each gain over
the refitted graph occurs in 15 of 16 matched groups. This comparison
also changes the available search and selected graph. It does not
isolate the effect of a particular missing predicate.

Both adaptive schedules witness history dependence on all 16 store
panels. The fixed blind menu never witnesses it through a repeated
final mask, yet its fresh store search reaches 2,501 hits. The largest
fresh select total is 3,562 with variance buying. Paired reaches only
1,611 despite its favorable linear-error diagnostic. These comparisons
are retrospective on the same 16 draws. Neither detecting the law
nor low error under a linear surrogate establishes exact-count quality.
