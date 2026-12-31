# Replay of the direct-first comparison

Internal D09 development review. I contributed to the underlying
conventional solver. This check takes its selected graphs as given.
It reconstructs the new buyer's choices using a separate enumerator
and checks the recorded deployments. It makes no claim about the
solver's optimality, training or approval of a scientific gate.

From evidence, with the `approval` subdirectories of `buy`, `16` and
`32` available under the supplied root, run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest receiver.review.test_direct_check
python -B -m receiver.review.direct_check receiver/.cache | cmp - receiver/review/direct_check.json
```

The [Python posterior reader](buy_check.py) supplies the independently
enumerated 26,880 guard rows, action coordinates and vote checks. The
first 14 noncommissioning actions constrain only the approval A.
Intersect its bit mask with each observed column or complement. Every
remaining A can pair with all 26,880 eligibility guards in either
mode. Thus a new direct probe has structural one-mass equal to
53,760 times its count of approving rows. Include the fixed-sign
linear control while compatible. Route is determined on commissioning.
Minimize integer distance from a half split over unused direct actions
with the smallest code breaking ties. Check each chosen code, signed
vote, mass flow and pre-reply digest. At 16 compare the full posterior
and the bit-mask result. The general Python reader then independently
replays the unrestricted entropy offers by grouping approvals with the
same demanded eligibility tests. No native solver invocation is needed.

The [deployment reader](outcome_check.py) checks physical charges,
signed histories, graph locks, calibration, D01 state trajectories,
equivalence witnesses and every graded bit. The production compiler
regenerates bytes. The program interpreter, reference simulation and
scoring are separate from production grading. Source hashes, repeated
decisions and lock consistency are required. The content digest excludes
separate timing ledgers.

All 80 histories, 2,400 post-opening decisions and 960 grade objects
matched. In the [receipt](direct_check.json), each structural pair of
counts gives distinct approvals and total compatible structural triples,
first at 16 then 32. Four groups retained one approval at 16 and
twelve retained two. No direct observation could separate Latch from
Recheck. All 16 paired prefixes coincided. Their truths differ on
123 of 4,096 shared goals. Under the [common-prefix assumptions](prefix_limit.md)
the frozen graphs must therefore incur at least 123 combined misses,
even with later reversal refitting. The distribution over the four
templates is 22, 15, 26 and 60. The first separating replies occur
between purchases 17 and 30.

The extended construction hit 3,688 Latch and 3,773 Recheck goals
out of 4,096 per law at 16, unchanged after recalibration. At 32
both fresh construction scales hit 4,070 and 4,060, or 62 combined
misses. All twins then had different transcripts. A distinct transcript
does not imply unique identification. Only 14 of 32 structural cases
had a single surviving triple.
