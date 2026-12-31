# Arbitration replay and legal ambiguities

Run from the evidence directory with a single numerical worker.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest council.review.test_pilot council.review.test_pilot_forecast
python -B -m council.review.pilot_check --base blind climb triples
python -B -m council.review.pilot_aliases blind climb triples
python -B -m council.review.pilot_check
python -B -m council.review.pilot_aliases
python -B -m council.review.pilot_forecast
```

The first two receipts retain the [earlier baseline](pilot_baseline.json)
and [its ambiguity diagnostic](pilot_aliases_fixed.json). The remaining
commands print the [full grade replay](pilot_check.json),
[ambiguities](pilot_aliases.json) and [forecast arithmetic](pilot_forecast.json).

## What was checked

[Independent generation](pilot_source.py) uses random pool replacement
or rejection, reconstructs four priority permutations, and combines
sets of lower-priority opponents to produce the strict majority. It
recreates all replies, tariffs, fresh words and target prices.
[Order checks](pilot_orders.py) cover all three elementary designs, the
adaptive prefix commitments, the first observable distinction in each
paired group, and score-baseline ranking. Zero never resets an open
trace. The second commissioning trace has a single clean acceptance.

The [integer reader](pilot_vm.py) uses the separate
[joints interpreter](../../joints/review/integer_read.py). It reads the
voter tables from their operands and checks the reset state of all 25
first tokens. For every one of 625 possible leader and previous pairs,
it checks every next token, all writes, the output and the transition
into the same state representation. This proves agreement with the
declared program for arbitrary stream lengths. The [grade
reader](pilot_check.py) also runs each deployment on the paid and fresh
streams. It checks train and goal bit hashes, frozen bytes, newly estimated
heads, Q, halves, inverse, caps, eligibility, and shared search charges.
Rational calibration and loss are within 3.0e−14 of all saved statistics.

There were 160 histories, 1,600 program records and 2,560 application
grades with 7,864,320 held predictions. Every path was eligible. The
peak recorded buyer cost was 1.143 CPU seconds and the peak fit cost
including emission was .670 seconds, rounding up. The largest program
used 49 instructions, three cells and 585 charged entries. Cost arithmetic
and repeated-history consistency cannot authenticate elapsed time or
prove chronological isolation.

A wrong duel count sums disagreements across the 276 nonidle pairs per
group. The separate mode count compares appeal flags. Equality of both
is sufficient by induction on decisions. A wrong duel can be witnessed
immediately on nonidle items. For a disagreement on mode alone, some
role beats two others. Present that leader, then the weaker of these
opponents, then the stronger. The last step succeeds only with appeal.
All witnesses can be padded to legal lengths. Thus the equivalence count
permits functionally identical rank decompositions.

## Where information is missing

The diagnostic [reader](pilot_aliases.py) uses the simulated truth
strictly after acquisition. For every visit to the true state, mark
an unordered role pair pivotal if toggling just that result would
change admission. A success against both different opponents, for
example, can survive either single reversal. When both arguments use
the same opponent, a reversal changes both tests at once. Taking the
union over time identifies exactly the isolated duel changes which
alter the clean tape, by the first differing decision.

Swapping adjacent priorities in one voter changes only their mutual
duel. In the three-voter case require that the other two ballots split
that duel. Among such changes absent from the pivotal set, find a
maximum matching. Each matched pair has a realizing voter. The swaps
commute because their roles are disjoint. All comparisons at one
step share the challenger, so at most one selected pair can affect that
step. Every subset of the matching preserves every clean decision,
hence the likelihood of the paid replies. For a fixed buyer random
stream it also preserves the adaptive history. A matching of size m
therefore gives 2^m distinct legal tournaments.

To certify distinct **goal** predictions, find the first pivotal member
of the matching along each recorded goal's true path. Previous steps
agree for all subsets. At that step a single membership bit determines
whether the decision changes. Each witnessed member therefore doubles
the number of distinct prediction vectors. Also test a separate matching
restricted to direct first comparisons. The field `visible` records the
larger certified exponent and `matching` the unrestricted exponent.
Across all four buyers, eight groups and both Leader and Appeal,
the minimum visible exponent is five at 16 and four at 32. Even at 32
every such case admits at least 16 different true displayed probability
vectors on the actual goals with identical paid likelihood. The construction ensures positive
prior support. It gives neither the total posterior weight of these sets
nor a numeric upper bound on Q. Changes can be rare, and most candidate
rankings remain outside this local family.

## Conventional search and observed quality

[Forecast checks](pilot_forecast.py) use integer sensor weights to
recompute all 9,600 selected marginal probabilities from 230,400
summarized representatives. Maximum error was 5.22e−15. The reader also
convolves the signed predicted masks with the specified 8% channel
to check the 1,200 entropy values, reconstructs all 445 constrained
allocations using the recorded natural acceptance rate, verifies the
conditional and point choices against the four scored centers, and
checks projected likelihoods and search counters for 320 shared fits.
The ordered-tuple prior and the most probable estimated family select
different families on 124 of those fits.

The retained centers, multiplicities, family evidence estimates and
covariance summaries are inputs. Their internal arithmetic can be
checked without reconstructing each hidden representative or unselected
word. This does not certify sampling convergence, the projection search,
the full ranking of the acquisition menu, or optimality. The ten tests
include direct reversal enumeration and altered decisions. Only the VM
test uses the production compiler to supply example bytes.

Mean Q of the conventional projection follows. Frozen at 32 refits the
head using the full tape and retains the 16-trace program. Cold at 32
searches again.

| Buyer | Case | At 16 | Frozen at 32 | Cold at 32 |
|---|---|---:|---:|---:|
| Blind | Leader | .93107 | .93186 | .93950 |
| Blind | Appeal | .85504 | .86092 | .90602 |
| Climb | Leader | .93398 | .93440 | .94305 |
| Climb | Appeal | .86357 | .86670 | .90247 |
| Triples | Leader | .91329 | .91452 | .92472 |
| Triples | Appeal | .83359 | .83504 | .85250 |
| Rival | Leader | .93902 | .93984 | .94695 |
| Rival | Appeal | .87976 | .88487 | .91028 |

The cold projection on rival orders identified the clock on all sixteen
changed cases and still got 312 Leader and 335 Appeal duels wrong in
aggregate. These are development comparisons on eight paired groups.
The ambiguity certificate leaves open how much of that error can be
repaired by better inference.
