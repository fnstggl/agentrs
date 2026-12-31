# Independent Afterglow cold-screen checks

Use the project Python at the evidence root. See also
[reference arithmetic and exposure](read_world.md).

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest afterglow.review.test_read
python -B -m afterglow.review.read_tape active rival | cmp - afterglow/review/read_adaptive.json
python -B -m afterglow.review.read_active | cmp - afterglow/review/read_active.json
python -B -m afterglow.review.read_decisions | cmp - afterglow/review/read_decisions.json
python -B -m afterglow.review.read_deploy base plain cover single active rival | cmp - afterglow/review/read_base.json
python -B -m afterglow.review.read_deploy challenge plain cover single active rival | cmp - afterglow/review/read_challenge.json
```

## What was recomputed

* All 200 paid tapes, including the noise sequence, reset and field counts,
  calibration probes and seals. Every one of the 38,400 readings matched.
  The schedules together consumed 89,600 moves.
* Every deployment graph, prefix digest, goal commitment, D01 feature byte,
  least-squares fit, score, one-unit hit count and price decision. This
  includes 4,200 artifact entries and 6,400 evaluations across five schedules
  and two stages. Repeated bytes within a tape share one verified execution.
  OLS uses the integer normal-equation denominator and accurately summed
  floating point numerators. Its zero-variance case returns the sample
  mean. The tolerance is 2e−11 for individual coefficients and Q, 2e−8
  for the sums of up to 1,024 scores. Maximum coefficient discrepancy was
  below 7e−15 and maximum Q discrepancy below 7e−16. Every eligibility
  decision passed. Peak recorded fit and calibration CPU was 1.681 seconds
  rounded up. Peak recorded fit memory was 167,016 KiB.
* Every main and Active static comparison over all 120 permutations.
  Augment the data with a weight .35 observation at zero predictor and
  response, eliminate the intercept, and project the free slope onto
  the closest permitted signed interval. Compare ties in permutation order.
  Reconstruct the stopping test, the log volumes, selected conditioned
  objectives for 2,400 main proposals, and the indices chosen by reported
  risk. The proposal score uses the stated complexity adjustments. Only
  ordinary unpenalized OLS supplies the actual deployment head.
* All 1,160 Active menus of 256 choices. Re-evaluate 5,333 logged programs
  on the prefix and menu, validate paid losses against the chain logs,
  recompute normalized weights, OLS, forecasts, disagreement, coverage
  and preferences. The largest forecast discrepancy was below 9e−12.
  Independent log1p arithmetic on the coverage term changed 168 first
  maximizers, all on single-program choices and with criterion loss at
  most 4.45e−16. A separate checksum pass preserves the original reduction
  order and uses the verified recorded weights. It duplicates every choice
  and criterion digest. Floating-point ties may vary on other platforms.
* The separate single-preset solver's static test over the four boundary
  faces and interior of its calibration box, selected dynamic projection
  SSE, and supported versus fallback decisions. All 160 unsupported
  prefix pairs retain the exact Consensus release with costs at least as
  high. For the Rival buyer I also verified static-entry decisions,
  672 static forecasts, 80 opening forecasts, cumulative work monotonicity
  and the final counter totals.

## Reading the receipts

Every entry of the summary arrays has six numbers. The first two are
mean Q and the mean unrestricted scalar ceiling for that same feature.
The last four are total one-unit hits out of 14,336 readings, groups
at Q at least .90, groups matching the canonical true graph bytes,
and groups matching its complete fresh feature sequence. Each combination
of law, buyer, method and deadline contains eight groups. Rows reuse groups
and goal instances. Arms with suffix `-cold` are rebuilt from the 32 orders.
Other 32-order scores use frozen 16-order bytes and fresh OLS.

On Rival the rebuilt Consensus, Minimum, Reheat, Reheat-minimum, Projection
and Peak match all 16 dynamic reference graphs exactly. Their Fade and Trail
mean qualities are .990777 and .990671. Even a perfect method cannot exceed
either by .03125 on these fresh fits. This uses only the score range, without
assuming that OLS on true features is optimal for clipped absolute loss.
It makes no assertion of unique identification or superiority outside this
panel. Projection frozen at 16 attains .952171 and .928332 after
the 32-order refit, with ceilings .962979 and .941682. Structural uncertainty
still matters there.

The independent readback takes the native search trajectories, supplied
candidate sets, deduplication of unexposed visits and synthetic nomination
risks as inputs. It does not replicate the dynamic optimization, the
specialist posterior tables or the remaining 528 specialist dynamic
forecasts. Combined fallback timing cannot be decomposed from these
archives. Bounds and arithmetic only address the recorded costs.
This is a development diagnostic.
