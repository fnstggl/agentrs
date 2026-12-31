# Ballot synthesis replay

The [registered methods](../synthesis.md) were replayed from public
practice parameters and paid histories. The [retrospective slot
analysis](../localize.md) was checked separately. From the evidence
directory, with the original pilot, synthesis and identity archives
present, run

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p work/.cache
g++ -std=c++17 -O3 -fPIC -shared council/review/insert_check.cpp -o work/.cache/council_insert_check.so
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared council/ballots.cpp -o work/.cache/council_ballots.so
python -B -m unittest council.review.test_synth
python -B -m council.review.synth_choice
python -B -m council.review.synth_grade
python -B -m council.review.synth_local
```

The [four tests](test_synth.py) include 48 cases comparing native edits
against a separate implementation, covering ties and a zero matrix.
Only the tests require the production native library. The three
commands print the choice, grade and localization receipts.

## Generation and selection

The [proposal reader](synth_ballots.py) shares the independent practice
reader's [feature arithmetic](council_numpy.py). Using PyTorch linear
and GRU primitives it reproduces every binary32 output digest before
rounding. It also checks the independent double-precision calculation.
Absolute logit discrepancies were below .000002. After scaling and
rounding, 74 individual matrix entries differed across 2,880 neural
calls including reused forecasts and both directions. No temporal sign
changed. The integer inputs use binary32 logits and double-precision
tanh as specified in the implementation.

The [edit reader](insert_check.cpp) removes a role and directly
scores its relationships at every final position. In a three-voter
program the other two orders fix a duel whenever they agree.
Otherwise the active ballot decides. Moving across an opponent changes
the signed objective by twice the crossed margin. The original sweep
uses the half difference, preserving the maximizer. For equal maxima
the current position wins, then the nearest higher position and
then the nearest lower one. The reader recomputes the full objective
after each ballot using 64-bit sums. All integer comparisons are safe
even in the original representation because the largest absolute sum
for a single reinsertion is at most 23,000.

The [decision audit](synth_choice.py) recovered all random starts,
carried proposals, collapsed relations, initial and final slot
digests, 3,520 rounds, 45,760 slots, 170,512,800 attempted position
changes and 880,878 accepted moves. It links the incumbent to the
original search, checks the score sets and integrated log likelihoods
for 14,430 distinct candidates counted within each scoring call, and
reconstructs all choices. There were 160 tied Direct maxima and 76
tied Evidence maxima across 160 histories. The retained earlier
candidates and temporal tie rules agree. Union kept the conventional
candidate on every history.

The [choice receipt](synth_choice.json) checks path sums including
shared scoring, prior conventional cost for Union, compilation and peak
memory. The largest billed fit took .716 CPU seconds rounded up. The
reader checks reset identities by joining the repeated candidate,
objective and byte hashes. It reproduces charged assessments from
the shared pilot counts and candidate multiplicities. Cache size is
checked against data-dependent bounds. Objective distances and
underlying conventional search counts are inputs to this check.
Elapsed times, chronological isolation and the quality of the
posterior approximation cannot be established from these logs alone.

## Released programs and counterfactuals

The [deployment reader](synth_grade.py) traces the two operands of
each disjunction, ballot sources, strict comparisons and writes.
It reuses the [pilot interpreter](pilot_vm.py) on the reset and all
15,625 leader, previous and challenger triples for every distinct
effective program. It checks byte locks, paid and held predictions,
fresh rational calibrations, both goal halves and the inverted
sentinel. The [grade receipt](synth_grade.json) covers 2,240 deployed
program records, 4,320 grades and 13,271,040 held predictions. The
maximum Q discrepancy was below 1e−14. Across the 160 paid histories,
cutting votes changed 63 behaviors and denying the previous operand
changed 32. Sham and restoration changed none. Every restored
program matched the original bytes.

For [localization](synth_local.py), bind each slot's priority lists
into validated, unedited pilot dataflows of the same size and policy.
All 2,181 hashes and all-state transition checks agree. The reader
scores the candidates by direct tournament execution and exact
recalibration. It checks the prefix log likelihood in the associated
objective record. Cyclic triple counts equal the number of triples
minus the sum over roles of the number of pairs beaten by that role.
The [localization receipt](synth_local.json) retains every history in
its aggregates. Q discrepancies were below 1.70e−14.

On the rival orders, scores at 32 were as follows.

| Law | Live frozen | Best frozen slot in hindsight | Fresh 32 | Conventional projection 32 |
|---|---:|---:|---:|---:|
| Leader | .93772 | .93880 | .94250 | .94695 |
| Appeal | .89066 | .89513 | .92333 | .91028 |

The best frozen slot lost to the cold conventional projection on
all eight groups of each changed law under these orders. On all four
buyers, the two changed-law mean hindsight scores fell below both
fresh comparators. Better selection among the existing slots cannot
close that particular gap. This is a finite-bank diagnostic using
held outcomes. It provides no bound for new proposals, and the
four reused schedules supply no additional independent groups.
