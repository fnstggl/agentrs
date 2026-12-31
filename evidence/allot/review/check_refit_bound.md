# Frozen counts and the combined comparison

Run from the evidence root with one numerical thread.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m allot.review.check_refit_bound
python -B -m allot.review.check_second_results
python -B -m unittest allot.review.test_check_refit_bound
```

## Feasibility from intervals of slopes

This post-hoc check concerns the goal set for each actual frozen program. Recompute the clean totals from the public generator using a separate ordered-chain calculation. Require the goal counts and graph digest to agree between the early and frozen deployments. Reconstruct both measured fits and the cold fit, then check hits directly from the individual saved forecasts and clean totals.

Group goals by emitted integer count x, then by exact target y, with multiplicity. For each count, distinct targets have disjoint hit intervals, checked even at radius 0.9000000001. An arbitrary fixed function of the count can take the most frequent target at each count. This sum of frequencies is both attainable with hindsight and an upper bound.

An affine prediction has the form mx+b. At each count choose one target to hit or skip that count. The feasible intercept interval for a chosen target is centered at y−mx with radius r. For any two chosen targets at different counts the intervals overlap precisely when the slope lies within distance 2r/|Δx| of Δy/Δx. Intersect these slope intervals incrementally. For each surviving slope all intercept intervals intersect pairwise, so their largest lower endpoint is at most their smallest upper endpoint. This proves joint feasibility. The reader searches this finite tree and prunes branches by the summed remaining bucket maxima. It uses exact fractions for the stored binary64 totals, and explicitly evaluates the returned line at every point. This method uses no enumeration of vertices of the original strips.

All 64 records match at 0.9 and at 0.9 ± 1e−10. The receipt lists method, law, group, affine optimum, arbitrary optimum, slope and intercept for each central certificate. The highest attainable score is 101/128 under either class, below 104. No frozen program in this subset solves its group even with an arbitrary count-only recalibration. The independently rebuilt programs solve 59 of these 64 entries. The entries involve just eight underlying groups reused across methods, buyers and laws.

The arbitrary bound applies even to an ideal procedure that sees all targets in advance, as long as its prediction is a fixed function of this count within the group. A rule that sees the original goal, uses additional graph state, changes predictions for identical counts or replaces the frozen program has more information. There is no general bound here on alternative early graphs or on other goals.

## Combined report

The prior 179-method endpoint commitment is reproduced from individual archives. The reader checks every one of the 895 method-law summaries and all 2,685 reported differences from the active adjusted reference. It verifies signs and denominators, all crossings and capped charges, hit and error arithmetic from 2,749,440 forecasts across 21,480 grades, resource summaries and source digests. The maximum discrepancy in a summed absolute error is below 5e−13. It also checks 5,728 pair-comparison agreements using packed truth arrays and verifies the held and paid count agreements and oriented slopes. For 256 records the flat local rule ignores the proposed projection, so these plane agreements describe proposals that have no effect on execution. Timing checks concern recorded values.

The count of all scheduled equal-cap contrasts is 399,170, including pairs beyond the displayed reference differences. The recomputed simultaneous radius is 2.036297 in fractions. Every interval clips to [−1,1]. This review checks the combined arithmetic against the previously replayed deployment archives. It does not repeat training, acquisition planning, inference or the full D01 interpreter replay.
