# An exact reconstruction can have a poor halfway estimate

**D09 remains on hold. Retire swatch grouping for superiority.**
A conventional procedure can reconstruct every grouping decision
under both changed rules using 32 paid orders. A live graph frozen
at 16 could at best tie this competitor at the second deadline.
The same procedure had worse accuracy at 16 than simply testing
whether the last two swatches were identical.

## What the observations tell us

The [editor](plan.md) asks whether an incoming swatch will join
the group or start a new one. The original lag representation
gives identical outputs on 0,3,15 and 12,3,15 in the identity
layout. Both new rules give 010 and 001. On the longer 0,3,3,15
the rules themselves disagree. Anchor gives 0110 and Consensus
gives 0111. Append repetitions of the final key to fit an order.
These examples are for evaluation. The real investigator only
receives the public names. The privileged graph uses seven or
thirteen delayed cells and an ordinary sign refit. Its predictions
were exact. In contrast the best possible deterministic readout of
the old bit still misses 34,592 and 34,658 decisions respectively
in the 114,688 ticks per changed class.

Three different obstacles appear in the [purchases](screen.md).

* Star and Spread repeatedly return to a central key. Even after
  the [coverage correction](spread.md) raises the number of keys
  seen by 16 from 30 to 64, all 224 comparisons at 16 and all
  480 at 32 give identical reports across the two laws. A complete
  pair graph still allows seven inequivalent majority rules plus
  Anchor. The fourth tick of the example above can distinguish
  changing the representative from keeping it.
* Chain confirmed a distinguishing triple by order 11 in every
  changed case. But its frequency counter treated the opening
  repetitions as extensive tests of keys 0 and 1. Neither key
  appeared again. Interchanging them preserved every paid bit.
  [Balanced](balance.md) changed only this count. It included each opening
  key in 15 or 16 later orders and certified the distinction by
  order 10. No single swap of two true bindings survived even at
  16 in these 16 cases. This local result leaves more distant
  explanations open. Conventional search still frequently lost
  accuracy after the correction.
* The [independent Active solver](review/rival.md) interprets the
  21 neighbors of an origin as the edges of a complete graph on
  seven vertices. It identifies the update, calibrates the
  omitted parity coordinate for majority and uses progressively
  finer containment tests on the other 42 keys. After 16 orders
  it has seen every name. Three sets of 4, 6 and 32 keys are
  interchangeable within sets. At least 4! × 6! × 32! distinct
  behaviors agree with the full transcript. At 32 all placements
  are resolved up to behavioral equivalence. This is a guarantee
  for the particular buyer, including the two mandatory openings.

An independent [exact counting calculation](review/active_bound.py)
bounds expected quality from these 16 Active observations by
93.3521% even allowing knowledge of the true representative and
previously visited goal bindings at each prediction. Granting a
later arbitrary binary flip to the frozen predictor still gives
an upper bound of 93.8309%. These bounds use uniformly random
layouts conditional on a transcript and the specified fresh
goal distribution. They do not bound other buyers or the
particular eight realized averages.

## Forecasts on fresh orders

Mean correct ticks in percent. Eight paired installations per
column. Fresh means a new fit with access to all 32 records.
Refitting just the sign of the frozen Active reconstruction at
32 leaves both scores unchanged.

| Buyer and fitter | Anchor 16 | Consensus 16 | Anchor fresh 32 | Consensus fresh 32 |
|---|---:|---:|---:|---:|
| Active, old lag | 69.84 | 69.78 | 69.84 | 69.78 |
| Plain, free simulation | 63.91 | 63.65 | 65.13 | 66.12 |
| Deck, free simulation | 63.66 | 63.71 | 65.70 | 65.28 |
| Star, free simulation | 64.30 | 64.20 | 67.08 | 67.23 |
| Spread, free simulation | 63.92 | 63.96 | 65.00 | 65.09 |
| Chain, observed boundaries | 65.26 | 64.86 | 68.51 | 68.63 |
| Balanced, observed boundaries | 64.41 | 65.47 | 69.07 | 68.24 |
| Active, free simulation | 65.62 | 66.14 | 68.31 | 68.02 |
| Active, observed boundaries | 65.41 | 65.25 | 67.99 | 67.67 |
| Active, containment | 68.13 | 68.30 | 100 | 100 |

Each general exchange search used six starts of 4,096
permutations per rule and rescored all seven parity choices
for each retained Consensus candidate. The [full results](scores.json.gz)
also include a fixed library, matched random generation,
the two lags, direct short comparisons, identical execution of
the challenge solver and the privileged check. No changed
frozen program outside the privileged arm reached .95. The
fresh containment procedure solved all 40 installations,
including the unchanged and relabeled controls. Its deterministic
audit matched. The competitive algorithm is the independent
conventional solve. There was no need for experience, late
learned revision or recipient transfer to establish this ceiling.

## Service and price

**Learned retention NOT_TESTED.** After 0, 1 and 2 whole
orders the old lag goes from 54.81 to 69.84 to 69.84 on Anchor
and from 54.82 to 69.78 to 69.78 on Consensus. The first
report arrives at move 34, so all primitive checkpoints through
16 have the zero-report score. The lag selector at orders 4
and 8 retained the one-report means. After the drop at 16 the
new reconstruction reached 77.01 and 77.37 at 24 and 100 at
32. The first tested .95 attainment on this sequence of new
fits was at 32. Frozen changed graphs were censored above 32.

For the [repeated service](service.md) at 4, 8, 16, 24 and
32, program bytes agreed at every deadline. Across 40 cases
rebuilding used .682 CPU seconds, ordinary memoization .726,
and keeping completed levels as well .657. The incremental
state peaked at 1,026 serialized bytes in addition to the
memo, whose entry count was recorded separately. One final
decision alone used .229 seconds. The measured saving misses
20% against both alternatives.

Seven schedules used 280 tapes of 32 orders
each, totaling 304,640 primitive moves and 286,720 reported bits.
Acquisition replay used no additional moves. Forty Active
purchases took .232 CPU seconds. Its campaign fits took .113
at 16 and .180 fresh at 32 before head fitting. The seven
primary judging runs recorded 44.82 seconds including head
fitting. Recorded peak was 49,768 KiB. No measured cap failed.
Compilation, design, storage, development tests and review are
incompletely charged. No total-efficiency claim.

There are only two changed laws. None of the 6,610 exploratory
[contrasts](contrasts.json.gz) excludes zero. A simultaneous
two-sided 95% Hoeffding allowance for 50,000 contrasts and
eight groups has half-width 190.45 points before clipping.
Resolving 6.25 points this way takes 7,429 independent groups.
The ceiling follows from construction independently of these
wide descriptive intervals. See [reproduction](reproduce.md).
No confirmation, replication, outside approval or advancement.

## Next measurement

Here, and in the [trail study](../plotter/decision.md), exact
calibration eventually identifies every key. Keep the question
of how to make a joint assignment from uncertain evidence.
Test a task where ambiguity is inherent in what the instrument
reports and the learned choice changes an executable state
update. Retain the strongest conventional inference available.
