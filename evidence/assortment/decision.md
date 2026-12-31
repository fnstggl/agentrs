# What aggregate errors taught the proposer

**D09 held. Retire this source after two revisions.** Experience
improved the programs offered to the selector. A conventional
solver still gave better forecasts on those same histories and
reached the maximum on Sticky with 32 adaptive purchases. Keep
that solver. The ranking language, conditional retention operation,
choice of experiments and compilation rules are supplied. No new
mechanism, safe transfer, confirmation or outside review is claimed.

## Predictions after a new display fit

Percent of correct votes, averaged equally over five buying methods
within each of eight groups. The two right columns are separate
fresh rebuilds. Every row here gave the same scores at 32 as at 16
when only the display was refitted. See [the full data](scores.json.gz)
for all releases, including the initial model, blind and fixed
alternatives, self-replays, oracle, subgroups and every buyer.

| Program selection | Static 16 | Sticky 16 | Static fresh 32 | Sticky fresh 32 |
|---|---:|---:|---:|---:|
| Whole-ranking replacements | 88.82 | 82.74 | 93.72 | 90.41 |
| Conventional projection | 92.77 | 88.45 | 97.17 | 94.73 |
| Conventional medoid | 92.58 | 88.07 | 97.14 | 94.79 |
| Flat feasible nominations | 87.14 | 83.50 | 89.87 | 87.81 |
| Fixed log ratio | 87.77 | 83.78 | 90.04 | 88.57 |
| Untrained network | 88.05 | 84.64 | 90.78 | 88.82 |
| 100 examples | 88.92 | 84.70 | 90.57 | 84.79 |
| 1,000 examples | 90.70 | 85.31 | 92.71 | 90.74 |
| 10,000 examples | 90.50 | 84.77 | 93.13 | 90.49 |
| Exchanged feedback | 87.60 | 84.48 | 89.46 | 88.05 |
| Revision 1, residual | 90.18 | 85.50 | 93.18 | 91.06 |
| Same draws, full tally | 90.39 | 85.16 | 93.45 | 91.45 |
| Same draws, damped update | 90.45 | 85.62 | 92.67 | 90.34 |
| Revision 2, shared profiles, learned | 91.57 | 87.40 | 96.45 | 94.20 |
| Shared profiles, fixed log ratio | 91.31 | 86.12 | 96.31 | 93.85 |
| Shared profiles, mean forecast | 92.45 | 87.91 | 96.99 | 94.42 |
| Shared profiles, medoid | 92.27 | 87.85 | 96.92 | 94.71 |

The independent [adaptive buyer and solver](review/read_rival.md)
are especially informative. At 16 the projection scores 96.00
Static and 97.66 Sticky and the medoid 95.89 and 97.79. At 32
both reach 99.95 and 100. Every Sticky history goes from
1,320–23,040 unordered possible populations to one. The eight
Static histories allow 8, 4, 1, 1, 1, 1, 2 and 2 possible tally
functions. Each selector recovers six. Revision 2 scores
94.83 and 96.92 on the very same initial histories. Against
the strongest of those two fresh 32 solvers its frozen deficits
are 5.12 and 3.08 points. The 100% ceiling alone prevents a
positive Sticky margin on this comparison.

The [Static bounds](review/choice_math.md) certify unresolved
behavior on 16,338 of 16,384 other profiles with only 14 free
orders. One fixed universal schedule would need at least 154
different final offers. This does not imply poor prediction.
The [prefix-flow solver](review/flow.md) scored 95.59 and
99.80 on Breadth Static. On 2,048 separate synthetic profiles
its [mean benefit from rebuilding](review/flow_gap.md) was
4.14 points, interval [2.86, 4.81]. This separate prior calculation
does not test the 1/18 margin against no growth. Across the five
schedules 30 conventional searches stopped at a cap. Keep the
eligible solutions and the earlier [witness failures](review/rival.md).
No exact posterior or adequate chain mixing is assumed there.

## Learning, nomination and choice

[Independent training replay](review/read_distribution.md)
matched 80,000 practice and 800 validation installations,
8,000 updates including credit exchange and 96 checkpoints.
Four-person validation squared error fell from .071906 to
.055348, versus .072349 fixed and .162613 exchanged. The
six-person deployment curve did not improve monotonically.

Holding first maximum paid agreement fixed, real versus fixed
proposal generation changed Static and Sticky from 87.47 and
83.05 to 90.16 and 84.26 at 16. Learned proposals had a higher
[hindsight maximum](review/read_bank.md) in all 20 changed
buyer-by-class-by-budget cells. Yet they contained a paid-exact
fit in only 15 of 40 histories per changed class at 16 and
none at 32. A sum of bin messages gives the same total over
every exact profile. More selection effort on that score cannot
resolve which individual choices belong together.

[Conditioning](condition.md) on two provisional assignments
increased exact coverage to 20 Static and 22 Sticky at 16 and
only one of each at 32. The [reconstruction](review/read_conditional.md)
shows no consistent gain from subtracting the anchors.
[Sharing 1,024 whole profiles](joint.md) from the conventional
solver then isolates the learned forecast. Even the mean of
those profiles beats the learned choice on both classes and
deadlines. The [selection check](review/choose_profiles.md)
finds that the learned and medoid choices coincide on just
6 of 80 inferred histories at 16. Better feasibility alone
does not correct the decision.

## New information, causality and transfer

On [40 reserve installations](review/read_delay.md) the
16 changed programs all first failed after 16. The other 24
stayed perfect. Reopening restarts the search on the available
evidence. These are paired development diagnostics.

| Decision | Static | Sticky |
|---|---:|---:|
| Frozen at 16, refitted at 32 | 94.84 | 95.91 |
| Membership cut | 94.84 | 80.26 |
| Sham or exact restoration | 94.84 | 95.91 |
| Reopen at 24 | 98.19 | 99.65 |
| Repeat original orders to 32 | 95.56 | 96.00 |
| Repeat only the opening after 16 | 94.23 | 95.93 |
| Suppress last eight at 32 | 98.23 | 99.76 |
| Reopen at 32 or replay | 99.93 | 100.00 |
| Conventional fresh at 32 | 99.88 | 100.00 |

Only Static 1013205 first failed after 24. At order 25 on
[20,20,20] the predicted last two nonempty bins were 5 and
7 with counts 1 and 5. All six actually chose bin 7. Both
fresh solvers recovered 1,536 votes. The frozen and suppressed
versions got 1,504. The difference range for this selected
single example remains [−1,1]. The supplied memory operation
matters for Sticky. Its sham is a symmetry and restoration
reproduces the original bytes. There is no demonstrated learned
invention or retained optimizer advantage.

[Reusing only the seven-byte selector](review/read_reuse.md)
after three recipient orders gave these percentages.

| Recipient | Absent or deleted | Intact or restored | Wrong or misleading |
|---|---:|---:|---:|
| Keep | 58.15 | 52.10 | 46.92 |
| Code | 58.15 | 52.10 | 46.92 |
| Single | 63.96 | 61.13 | 49.46 |
| Static | 79.72 | 79.58 | 70.73 |
| Sticky | 70.02 | 77.05 | 69.60 |

At four orders every arm agreed. The probe identified the rule,
though two Sticky banks still missed an exact fit by two counts
of L1. The separate [post-hoc guard](review/read_guard.md)
restored the incumbent on all 192 Keep and Code deployments
and left 288 other outcomes unchanged. Matching the ascending
program does not prove it correct. Single still lost 2.83
points and a misleading instruction cost Static 8.99 points.
Keep conservative defaults. Reject a general or safe benefit.

## Work, precision and disposition

Five main buyers used 6,400 orders and 32,000 moves. Buying
cost 7.647 CPU seconds and replay 7.449. Training used 1,939,200
orders including validation and 201.62 recorded CPU seconds,
about 5.04 seconds per main installation if allocated over 40.
Repeat setup and outer checkpoint I/O are extra. All 26,040
main and service grades met the caps. Peak fit with head
1.954 CPU seconds and 146,524 KiB. The shared ranking table
can persist between calls. [Recharging up to .865 seconds](sensitivity.json)
for setup on each nontrivial learned path keeps all 20,400
affected-stage grades eligible, maximum below 2.774 seconds.
These are charges, including shared work per arm. They cannot
attest isolated clocks or total project cost.

The [delayed and transfer bills](diagnostics.json.gz) retain
all 1,680 additional grades, zero misses. Delayed buying,
replay and per-release fits with heads cost 8.598, 8.724 and
58.377 CPU seconds. The donor pool already charged 7.096
for full purchases, 5.193 for 16-order fits and .120 for
their heads. Local stripping cost .099 primary and .213
misleading. Forty messages total 280 bytes per treatment.
Recipients bought 160 orders for .0045 seconds. Fit plus head
cost 36.966 across original releases and 37.981 with the
guard. Shared generation is charged per arm. Separate external
execution and reader checks are outside these fit figures.

**RETENTION_UNSUPPORTED.** In [repeated service](review/replay_service.md)
fresh, cached and incremental work cost 8.869, 8.432 and
7.684 CPU seconds. Warm took 7.378, a 3.98% saving against
the fastest exact implementation, short of 20%. Erasing the
retained distribution took 7.071. Final only took 3.696.

All 19,660 [main contrasts](contrasts.json.gz) and 600
additional paired contrasts span zero. Eight independent
groups and the 50,000-comparison allocation give a conservative
simultaneous radius of 190.45 points before clipping.
Reaching a radius of 1/18 would require 9,402 groups by this
bound. Repetition cannot remove the observed active ceiling.
Independent internal readers reproduced the recorded grades
and checked the mechanisms as scoped in their reports. No
outside sign-off, locked replication or promotion.

Carry forward the question of assigning joint responsibility
from aggregate errors. Test it when two moving objects can
occupy the same position and physically change one another's
next motion. This removes the decomposition into independent
fixed contributors. Keep a strong conventional reconstruction
and first test what can actually be distinguished by a sensor.
