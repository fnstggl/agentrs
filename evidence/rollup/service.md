# Can the trained proposer save work between requests?

An operational check separate from durability, on the active buyer.
The learner in this study writes only at 16, so use 16 and 32 as
the two service deadlines. Also serve a single request at 32. No
earlier request uses evidence or even a graph selected at 32. Each
request needs forecasts on 64 fresh 13-tick measurement logs, with
entries drawn uniformly in −3..3 using Python Random(9745102 + 64g + n)
by partition, tick and channel for group g at deadline n. No test
reply becomes evidence. Include every case. Measure last, whole,
all-tick accuracy and absolute error. Missed and subsequent deadlines
give zero accuracy. Single-threaded CPU. Limit each stream to 4 seconds
of cumulative fit and service CPU, 1 MiB serialized state and 1 GiB
process peak, with shared immutable weights. Log loads and scoring
outside the limit along with monitoring and the common cost of the
previously acquired evidence. Fit and application of the graph are
inside the limit.

For each of the direct writer, seeded native fit and native baseline,
start with the 16 graph. Charge recorded selection work on the paid
prefix. Charge generation and checks for the writer, the extra native
work for the hybrid and the full recorded fit for the native arm.
Remeasure serialization and execution, and allow any method to save
its graph. Score three implementations

* Reconstruct using the same choice on the initial prefix, charging
  its original selection work again, then refit on the current prefix.
* Cache ordinary program bytes, fit on the full prefix each time.
* Cache the same program with its two cumulative sign errors, update
  only on new evidence. This generic method equals the full available
  retained learner state for this task.

Include a fresh native reconstruction on each entire prefix at both
deadlines. No obligation to run a redundant earlier fit for a single
request. Use the same recorded choice and charge in identical
recomputations. This is a trace-based cost comparison. It depends
on historical times and omits repeated cold-start overhead. Do not
claim precise speed improvements from it. Require 10% less cumulative
work than every generic alternative with quality preserved within one
point across deadlines and paired uncertainty support for any positive
retention claim. The ordinary sufficient statistic is available to
every method and this writer retains no additional learned state.
Cache savings cannot establish such a claim.
