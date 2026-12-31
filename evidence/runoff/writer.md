# The writer learns wiring, but its frozen graph loses

**D09 development hold.** The 54,538-parameter recurrent writer
learned where and when to connect trays from signed meter outcomes.
The first program after all 32 measurements recovered the wiring and
timing on all 32 fresh structural tasks. It never recovered every
capacity. The trained writer with conventional search still lost to
ordinary cold search in the frozen comparison. The same writer shown
only solo probes during proposal did as well or better after full
selection. This evidence does not establish invention superiority.

## What changed with practice

Accepted means out of 2,048 in each law. For each column the order
is 16, same bytes refitted at 32, independent fresh construction at
32. See the [full results](writer_results.json) for individual groups,
all controls, costs, absolute errors, timing, links, censoring and
the separate original eight-group cohort.

| Procedure | Direct | Transit |
|---|---|---|
| Starting volume feature | 106 / 195 / 195 | 152 / 226 / 226 |
| Fixed mass and independent trays | 748 / 788 / 788 | 705 / 722 / 722 |
| Random logits, first | 603 / 593 / 593 | 540 / 518 / 518 |
| Untrained, first | 475 / 448 / 507 | 482 / 485 / 441 |
| 100 episodes, first | 795 / 817 / 753 | 1097 / 1115 / 1391 |
| 1,000 episodes, first | 1189 / 1197 / 1232 | 1379 / 1426 / 1636 |
| 10,000 episodes, first | 1384 / 1415 / 1503 | 1355 / 1385 / 1695 |
| Within-episode scramble, first | 703 / 702 / 938 | 715 / 711 / 814 |
| Across-episode scramble, first | 270 / 292 / 300 | 254 / 288 / 292 |
| Solo-only proposals, first | 1133 / 1165 / 1165 | 1164 / 1201 / 1201 |
| Best residual of the learned proposals | 1501 / 1545 / 1503 | 1426 / 1483 / 1695 |
| Learned proposals with capacity search | 1616 / 1660 / 1991 | 1624 / 1667 / 1961 |
| Same after targeted exchange | 1322 / 1355 / 1532 | 1367 / 1389 / 1508 |
| Solo-only proposals with capacity search | 1628 / 1671 / 1991 | 1689 / 1738 / 1966 |
| Random logits with capacity search | 922 / 965 / 1022 | 900 / 870 / 1002 |
| Local pooled search | 1591 / 1631 / 1990 | 1638 / 1681 / 1987 |
| Full measured profile | 1608 / 1656 / 1990 | 1692 / 1740 / 1987 |
| Posterior decision | 1662 / 1687 / 1967 | 1637 / 1665 / 1979 |

At 16 the writer with capacity search trails the posterior on
Direct by 2.25 points and the profile on Transit by 3.32. At 32
the frozen writer trails fresh profile by 16.11 and 15.63 points.
Reopening changes the question. The earlier cohort also fails,
at 702 / 689 / 1019 and 705 / 715 / 1020 with capacity search.
It ties ordinary fresh search there. For both main and historical
cohorts, the simultaneous 95% paired bounds cover zero. For the
226,260 pointwise comparisons of hit, link and timing rates take
the observed paired mean ±1.4151 for the 16 fresh groups or ±2.0012
for the eight earlier groups and intersect with [−1,1]. These
conservative Hoeffding intervals condition on one practice history.

## Where performance goes

* At 16 the first proposal gets 45 and 44 of 64 directed links with
  correct timing. The entire slate contains the right topology every
  time. After capacity search the chosen model gets 55 and 50 links
  and every link on 13 and 11 of 16 cases. Even the best candidates
  have incorrect capacities somewhere on every setup at that point.
  At 32, exactly one and two complete correct models are selected.
* In the **grader only**, allow a different optimal selection at each
  deadline over all 32 raw and 32 tuned 16-prefix proposals plus both
  controls. Fitting the allowed head on all 32 still gives at most
  **1,879 and 1,870** on the actual panel. Ordinary fresh search already
  beats this by 111 and 117 hits. See the [per-unit finite
  bound](envelope_limit.json). This rules out pure reranking of these
  frozen slates. It does not rule out different proposals or experiments.
* Suppressing the last eight readings changes 16 and 15 first programs
  out of 16 at fresh 32 but changes only three final exports per law
  after selection using all data. These reduced views get 1,995 and
  1,977 after common capacity search. A changed state tuple alone
  would not establish changed bindings. Actual supervised questions
  are the held responses and reconstructed observed values. The
  known schedule allows retrospective forecast checks, with no
  intervention credit for predictions made after tape collection.
* Swapping destinations costs 294 and 257 hits after search at 16.
  Reordering entire terms costs zero, and restoration is exact.
  Substantial performance survives the cut relative to the fixed
  library. The earlier cohort's cut on tuned Direct even increases
  performance from 702 to 708 and from 689 to 711. These are failed
  gate requirements. The unguarded first program also badly harms
  Keep, Flip and Local at 32 with 32, 29 and 319 frozen successes.
  The supplied guard and tuned selection each restore all 2,048 in
  each control at both budgets without establishing a harm bound.
* On the fresh cohort the tuned frozen program reaches 90% by the
  first deadline in three and five groups respectively, and in
  one additional group per law at 32. Twelve and ten are censored.
  The corresponding total capped purchases are 464 and 432 over 16
  groups. Every setup really incurred the full 32 for the experiment.

## Attribution and cost

The public inputs are the openings, solo floods, joint probes and
their signed replies. Two tied message-passing rounds learn directed
edge, storage, timing and calibration scores. A soft matching predicts
purchases under the supplied tray arithmetic. The beam grows bindings
from separate sites, infers a common delivery law and compiles a
single graph using ordinary integer operations and delayed stores.
The designed features, coverage, normalization, response tables,
four-link mask, timing convention, beam, profile objective, compiler
and conditional sweeps are human-supplied. The learned parameters
rank these compositions. The pilot cannot credit unsupervised
discovery of the arithmetic, learned stopping or a general researcher.

The 10,000 charged practice episodes used 320,000 readings, 1,820,000
ticks and 5,460,000 settings. Each learner used 2,000 updates on
the same data. Real, within and cross runs recorded 79.86, 78.49
and 80.75 CPU seconds plus setup. The real optimizer checkpoint and
weights together take 674,571 bytes. At 80 fresh setups the real
fit alone amortizes to about one CPU second and 4,000 practice
readings per setup before evaluation. All 6,000 gradient norms
before clipping exceeded the clip threshold. The 40-step restart
check matched exactly. The additional within-episode scramble was
kept after discovery of a control implementation mismatch. Across
episodes 109,686 joint readings come from an apparently opposite
sign. See [the practice review](review/training_check.md).

The fresh buyer used 2,560 more readings, 14,560 ticks and 43,680
settings. Each writer condition considers 32 timing and binding
proposals, scores both controls and performs 9,632 profile
evaluations in the capacity sweeps plus 34 initial evaluations.
Fresh export across all writer conditions cost 16.13 CPU seconds,
reverse reset replay 16.22 and separate grading 48.22. Local search
spent 55.76 CPU seconds locking and 16.05 grading. Profile and
posterior together spent 96.10 locking and 8.86 grading. All fresh
profile calls stayed under three CPU seconds. Costs exclude
interpreter setup and separate verification. No total cost win.

An [independent writer replay](review/writer_check.md) reproduced
the trained forward passes from checkpoint tensors, all 69,120
proposals, 20,400 fits and 7,517,315 ticks. The earlier groups add
40 reused tapes without new purchases. This is a development audit.
External G1 and promotion verification are unresolved. No independent
confirmation, retention or transfer claim. The [next test](value.md)
changes the acquisition policy while holding the writer fixed.
