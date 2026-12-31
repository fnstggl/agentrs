# Independent readback of the job shop pilot

All four histories agree with the generated prices, legal purchases and charges.
The conditional solver on its own orders reaches 1,024/1,024 on each changed
law at a fresh 32 fit. Replaying the graph frozen after 16 and refitting only
the meter reaches 24/1,024 Coupled and 29/1,024 Handoff. Its original 16
scores were 73 and 53. The conditional solver fits both the conflict pattern
and directed incidence on Handoff at 32. Coupled permits orientation changes.

## Coverage

* The calendar reader rebuilds mechanism draws, Gaussian disturbances, paired
  prices and all 128 long orders per group. It independently constructs D01
  byte strings, uses the earlier separate interpreter in
  `aliases.review.reference` and compares against longest paths computed from
  predecessor operations. It checks the collision witnesses, relabelings and
  960 true-graph refits. It also regenerates both fixed buying schedules.
* The lock reader checks every retained search profile, choice, protected
  threshold and control, both prefix commitments, every graph and grade,
  and resource eligibility. The 2,320 program exports and 3,480 scored refits
  cover 445,440 long predictions. The largest error against rational head
  arithmetic is below 1e−12 on predicted prices, with all distances to a hit
  boundary greater than 0.00011. Calibration uses earlier review routines in
  `bitcost.review.meter` and `bitcost.review.frontier`.
* The batched reader separately implements both shop laws and the recorded
  random proposal process. It checks all 80 native search runs in group
  481600, with 20,971,520 proposed changes and 10,240 saved snapshots.
  The committee readback checks all 1,160 rankings on 296,960 potential
  orders, including 6,533,120 forecasts. It computes variance via weighted
  pairwise differences. It regenerates 120 committee search banks at prefixes
  3, 15 and 31. For all other rankings the recorded candidate banks are inputs.
* The incidence reader constructs each anonymous child by grouping labelled
  pair choices under the current symmetry group. For suffix counts it averages
  over permutations of unused vertices and independent flips of unresolved
  Coupled twins. If a permutation fixes F vertices and has T transpositions,
  it fixes F(F−1) directed pairs or F(F−1)/2 + T unordered pairs. Raise
  to the unassigned length before averaging. The reader checks attainable
  ticks, weights, signal orientation, controls, whole-bank deferrals and the
  chosen order's observed entropy, outcome mass and charges. It does not replay
  the challenger's random and mutation search for alternative orders.
  It reconstructs all sampled completions, proxy goals, medoid decisions and
  edit sweeps. Counts condition on hard integer readings and family choice.
  Gaussian noise could make these wrong elsewhere.
* The 400 service calls agree on prefix, retained state, work counters, emitted
  bytes, coefficients and scores. The check includes deferred expansion on
  resumption. Four requests cost 12.61 CPU seconds across the histories with
  carry and 18.30 with reset, a 31.07% saving. Seven of eight groups exceed
  20%. The final-only comparison shows a 0.23% CPU increase. Logical retained
  data peak at 6,125,851 bytes. Clocks and peak RSS are recorded measurements
  whose aggregation and eligibility were rechecked. No timing rerun, checkpoint
  serialization experiment or learned retention test was performed.
* The aggregate reader checks 18 archive digests, 29 methods, first crossings,
  censoring, 10,295 contrasts, the radius, each directed and undirected error
  and all short and long tick agreements. It independently computes the finite
  signatures, orbit counts and counting terms in the universal recovery bound.
  Correctness on every possible long order is a separate criterion from
  agreement on these particular 128 trials.

## Conditional ambiguity on the challenge orders

An additional evaluator calculation reveals the true timing law, all machine
pairs except those for types 22 and 23, the clean meter and the exact paid
ticks. These two fixed types never occur by 16 on any changed history.
All 56² ordered choices are equally probable under the stated independent
population prior conditional on that information. With the same noise,
equal ticks give equal prices and hence the same adaptive actions by induction.
The argument conditions on the model's population draws, treating the
installation key purely as a simulation device. It does not infer a prior over
the eight published simulation keys.

For each long goal, group the surviving possibilities by terminal tick. The
rate is at least one, so the intervals within 0.45 of different prices are
disjoint. Even an unrestricted predictor with the extra information can hit
at most the largest group. Choosing its price attains that expectation. The
receipt records exact sums, denominators and a conflicting witness per
installation. Across the eight observed conditional cells the mean optimal
expected fraction at 16 is 51.47% Coupled and 55.20% Handoff. Conditioning
additionally on the actual 32 clean ticks leaves four ordered alternatives
for Coupled and one for Handoff in each cell, all agreeing on every goal.

These are conditional calculations on fixed goal lists, with evaluator
information never supplied to a buyer. They neither bound an individual
realized score nor integrate over all possible installations, adaptive
transcripts or future 32 outcomes. They make no assertion about other buyers,
what a frozen graph could achieve after a late refit, or confirmation.

## Replay

Run from the evidence directory with NumPy, GCC and libstdc++. Each reader
prints its corresponding JSON receipt. The aggregate reader compares the
four adjacent calendar and lock receipts with the underlying archives.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
session=$(mktemp -d)
g++ -std=c++17 -O3 -fPIC -shared -ffp-contract=off makespan/review/calendar_stage.cpp -o "$session/check.so"
python -B -m unittest makespan.review.test_calendar_read
python -B -m makespan.review.calendar_read
python -B -m makespan.review.calendar_read makespan committee challenge
python -B -m makespan.review.lock_read
python -B -m makespan.review.lock_read makespan challenge-challenge search-challenge search-committee
python -B -m makespan.review.stages "$session/check.so"
python -B -m makespan.review.voting "$session/check.so"
python -B -m makespan.review.service_read "$session/check.so"
python -B -m makespan.review.aggregate_read
```

The second calendar and lock commands produce `calendar_feedback.json` and
`lock_feedback.json`. The other filenames use the module stem. Byte comparisons
of numerical states depend on the original random-number and floating-point
conventions. The checks operate on released synthetic data only.
