# A better assignment estimate does not survive the freeze

D09 development. Retire allocation after two substantive revisions.
Preserve conditional integer inference and both analytical approximations
as competitors. No confirmation panel, no independent external approval
and no promotion. Repeated service gives **RETENTION_UNSUPPORTED**.

## What improved

The [first writer](diagnosis.md) induced two local updates for handling
unmatched requests. The [second writer](second.md) keeps a covariance
matrix when combining price evidence about shared attributes. A supplied
Gaussian moment calculation now does most of the work. The 242 learned
parameters multiply two outputs of that calculation. They change purchase
and binding decisions but fail to beat the supplied calculation consistently.

All scores below count hits in 1,024 new long orders per law. Columns
within each cell give 16 observations, the same program refitted at 32,
and a new program at 32. The first eight rows use exactly the same
active purchases. The [full table](second_results.json) also includes
all group scores, costs, control cases, mean errors and first crossings.

| Buyer and inference | Queue | Flexible |
|---|---:|---:|
| Active, first writer | 292 / 177 / 145 | 375 / 122 / 71 |
| Active, second writer | 655 / 269 / 960 | 617 / 144 / 885 |
| Active, analytic six | 641 / 246 / 956 | 615 / 187 / 906 |
| Active, analytic 48 | 649 / 250 / 969 | 657 / 178 / 941 |
| Active, rotated credit | 480 / 236 / 883 | 567 / 173 / 776 |
| Active, conditional integers | 660 / 267 / 948 | 686 / 170 / 947 |
| Active, predecessor removed | 62 / 66 / 61 | 189 / 163 / 221 |
| Active, sham or restoration | 655 / 269 / 960 | 617 / 144 / 885 |
| Blocks, second writer | 544 / 425 / 667 | 559 / 349 / 672 |
| Blind, second writer | 150 / 184 / 169 | 230 / 218 / 241 |
| Learned buyer, second writer | 546 / 232 / 884 | 640 / 126 / 912 |
| Learned buyer, conditional integers | 617 / 260 / 870 | 632 / 171 / 917 |

At 16 the active learned calculation loses 0.49 and 6.74 percentage
points to conditional integers. Its frozen fit loses 68.36 and 78.42
points to the same competitor rebuilt from all 32. Removing seven
predecessor references actually **improves** frozen Flexible by 1.86
points. No measured harm on the three control laws at these caps.
[Review of every variant](review/check_sites.md) includes all secondary
cuts, shams and restorations. The separate [optimizer replay](review/ep_replay.md)
checks all 1,332 training updates. The [joined review](review/check_refit_bound.md)
matches all 21,480 grades. Its 256 projection checks on flat rules
concern unused proposals only. The 100, 1,000 and 10,000 checkpoints
score 3,257, 3,269 and 3,263 out of 3,600 held pair readings. Unadjusted
six and 48 sweeps score 3,260 and 3,262.

The new buyer used the estimated covariance for uncertainty and
expected directional change. Its utility function is supplied.
[Reconstruction](review/check_invest.md) changes 983/1,200 purchases
when the learned adjustment is suppressed. Reflecting the last price
changes 1,038/1,160 conditional choices. This demonstrates responsiveness.
The measured quality relative to the original buyer is mixed. Alternatives
at the same prefix have no separately bought outcome.

## Two distinct losses at 32

Of 128 new **purchases** after 16 in each changed class, the frozen
program predicts only 25 and 21 counts correctly. Refitting takes
average signed slopes from 2.43 and 2.41 to 1.45 and 1.12. Evaluating
each fixed graph even with access to all **goal** answers as a diagnostic
gives the following [bounds](refit_bound.json).

| Count-to-price map on active second writer | Queue | Flexible |
|---|---:|---:|
| Actual refit | 269 | 144 |
| Best possible affine fit | 660 | 649 |
| Best arbitrary mapping by count | 662 | 654 |
| Actual cold rebuild | 960 | 885 |

A hit constrains the intercept and slope to a closed strip. When two
distinct counts are hit, some optimal solution occurs at a vertex from
two nonparallel boundaries. A constant solution suffices if only one
count is hit. Enumerate those candidates using integer arithmetic, with
the binary64 targets exactly represented and the hit radius perturbed by
±1e−10. For an arbitrary map take the largest clean response multiplicity
per count, since the corresponding hit intervals are disjoint. Across
both active buyers, the second writer and integer challenger, no frozen
count mapping can reach 104/128 on even one changed instance. The
cold fits reach that target in 59/64 rows, reusing eight paired groups.
Calibration explains much of the loss. It cannot restore missing distinctions.

## Diagnostics that permit actual edits

[Full auxiliary scores](aux.json) include paired effects. The
[late cohort](review/late_check.md) first separated at calls
27, 25, 27, 25, 31, 28, 31 and 25. Even a common omniscient code per
goal in 0..8 with two arbitrary affine heads after disclosure could
score at most 204/256 on the best pair of those tapes. This restriction
belongs to that late experiment only.

On common refits, advancing the snapshot yields 711/687 hits against
144/322 frozen, 171/608 without the last eight, 139/328 repeating
earlier evidence, 164/714 neutral, 134/169 exchanging twin suffixes,
706/687 fresh six, 707/684 fresh twelve and 695/678 fresh integer search.
Restoration reproduces the advancement. Neutral and exchanged evidence
with a common refit consume 40 observation positions. Their own refits
give 173/716 and 162/174. Fresh six ties advancement on Flexible and
neutral beats it. No independent positive late advantage.

[Recipient replay](review/field_check.md) accepts two of eight Queue
donors and zero Flexible donors. Intact gives 460/262 against 392/262
for local, deletion, reversed and misleading packets. Reversed and
misleading are always rejected. Progress alone yields 392/319.
Bypassing rejection in a later diagnostic gives 385/143 with a new
donor-specific refit and 636/618 using the local computation to calibrate
the very same donor counts. This last substitution is outside the
registered comparison and requires both computations.

Serving four calls from retained three-sweep updates costs 4.031 CPU
seconds across 40 investigations, against 3.910 after clearing the state
and 4.128 for six fresh sweeps. Savings relative to fresh six amount
to 2.35%, below 20%. Quality loses 9.57 points on Queue at 16 and
3.13 on Flexible at eight. Only fresh six qualifies at every deadline.
With one request the two three-sweep outputs agree exactly. The service
summary counts 425 comparisons keeping one-call schedules separate.
The more conservative [review](review/service_check.json) includes
cross-schedule comparisons at 32, giving 495. Use the larger family.

## Limits, costs and next question

The [179 deployments](review/check_allocation_bounds.md) generate
399,170 within-law and within-budget contrasts. With eight groups
conditional on one practice history, the simultaneous two-sided 95%
paired Hoeffding radius is 2.0363 in fractions. Every interval clips
to [−1,1]. At that multiplicity it would take 82,931 independent groups
even to shrink this conservative radius below two points. This is a
precision illustration, not a proposed panel. Do not scale a point
failure. The late, recipient and service score radii are 1.646, 1.412
and 1.573 rounded up, also uninformative about positive effects.

Shared practice costs appear in the [first diagnosis](diagnosis.md).
The final adjustment fit used 49.32 CPU seconds, or 1.23 amortized over
40 active investigations. All six additional training runs cost 112.28
seconds together. Each adaptive buyer purchased 1,280 readings for
15,760 actions. Original and learned acquisition used 93.99 and 63.65
seconds respectively. Fitting the full second suite cost 22.50 and
29.55, with 79.53 and 82.52 for grading. The late tapes cost 31,520
actions. Recipient discovery used 2,976 actions before 1,312 new actions
and 1,361 total intact packet bytes. Service shared the original buyer
and 1.76 seconds of model setup. Each decision includes output fitting,
with 33.02 additional seconds for service verification and goal scoring.
No cap forfeits. Development, compilation, process startup, disk costs
and independent checks are incompletely metered. No total savings claim.

A balanced comparison can fix a joint relation while all marginal sign
updates stay exactly zero, as shown by the [scalar check](review/ep_replay.md).
The next question is whether learning to retain **relations** can help
when symmetry makes every single sign uninformative, even with more
data. Keep this separate from the frozen calibration loss already measured.
