# Independent production-line replay

The [reader](departure_check.py) uses saved acquisitions and fresh
load seeds. Its [timing calculation](departure_math.py) works from
worker availability and cumulative demand. For a job entering a
chain at time t, let P be its service total before each worker and
A the worker availability before this job. The start vector equals
P plus the running maximum of t and A minus P, with subtraction
inside the maximum. Update availability to completion at free
handoffs and to the next worker's start at obstructed handoffs.
At a fork, start both arms from the same arrival and take the later
completion as the final chain's input. This permits independent
recovery of all departure vectors from public inputs and specifications.

## Identification

The rank burst gives a delay of twelve plus the number of operations
remaining from the tested station, inclusive. The second job holds
the tested position until tick twelve. With all-one service the third
job would reach that position by tick eleven on a free line. A blocked
approach may hold its previous worker until twelve, which still permits
the tested position to start at twelve. Earlier obstructions cannot
extend this beyond twelve. The other arm of a fork finishes by four.

After reading the twelve distances the checker enumerates all 331
line descriptions or all 16 arm placements. It filters them against
every observed departure at lots 8 through 14 and both locks. Arm
exchange identifies two descriptions of one function. The three
membership probes resolve the fork at lot 9.

**Every line is identifiable by lot 13.** After ten boundary tests,
zero obstructions imply a free line. Three require the last position
to be obstructed. Four require it to be free. No other count is possible
on a legal device. The registered final boundary probe and all later
purchases still count. The first unique prefix was 9 for twelve cases,
12 for 38 and 13 for ten. All 60 instrument cases had perfect grades
for both the derived and pooled fits. This establishes a conventional
ceiling for this grammar and measurement protocol.

## Scope and limits

The [receipt](departure_check.json) covers 240 tapes, 7,680 lots,
46,080 job replies, 599,040 input integers and all 36 recorded
collisions of the installed scalar. It checks purchases, candidate
departures, entropy rankings, prefix commitments, orientation costs,
program digests and resource counts, frozen and fresh scores, the
incorrect-sign control, and 21 expanded searches. Across 1,881 graded
programs it reproduces 1,926,144 departure values, with sentinel
results counted separately. Selected score triples give exact final
departures, correct job times and total absolute error. Expanded
scores apply only to the flagged subset.

The checker shares the compiler for byte regeneration and tests
direct execution on synthetic fixtures. It checks 3,975 listed
survivors across 741 searches and reconstructs synthetic agreement
for the 657 searches whose retained bank was fully exposed. The
other 84 searches omit some internal representatives. Native pruning,
counts outside the instrument proof and omitted proxy choices are
not independently certified. Timing and memory checks use the
recorded measurements. No new operation was learned or assessed here.

From the evidence directory, run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m departure.review.departure_check | cmp - departure/review/departure_check.json
python -B -m unittest departure.review.test_departure_check
```

An optional input directory such as `departure/.cache/public` reads
the unpacked public records and skips machine-specific timing and
peak memory totals.
