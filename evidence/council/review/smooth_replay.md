# First revision of ballot generation

Reproduce from the evidence root using the [earlier ballot reader](synth_check.md)
and existing public archives. The [four tests](test_smooth_replay.py)
cover a hand-integrated uncertain incumbent, complement invariance,
the two inference paths, the tie distinction and a frozen head check.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p work/.cache
g++ -std=c++17 -O3 -fPIC -shared council/review/insert_check.cpp -o work/.cache/council_insert_check.so
python -B -m unittest council.review.test_smooth_replay
python -B -m council.review.smooth_choice
python -B -m council.review.smooth_replay
python -B -m council.review.smooth_tie
```

The [choice reader](smooth_choice.py) checks the original initialization,
assignment of practice weights by group and the two interventions. It uses
the submitted soft feature transform and an independent hard assignment.
It reconstructs single-precision logits with linear and GRU primitives and
compares to the independent NumPy forward calculation. All 3,520 binary32
hashes and rounded utility inputs agree. Rounding the double-precision
path instead changes 48 matrix entries counting both orientations and
reused calls. No route decision changed.

The [receipt](smooth_choice.json) accounts for 45,760 local ballot slots,
203,943,576 tested positions, 1,188,865 accepted moves, 15,110 unique
candidate scores counted per block, and 160 reset links. It recomputes
paid marginal likelihoods, verifies all selection rules against the
recorded projection distances and checks per-method and shared charges.
The largest billed fit used under .565 CPU seconds. Union selected the
conventional incumbent in all 160 installations. Shared feature and
projection evidence, practice training and native search convergence are
outside this check. Historical timing and order cannot be authenticated
by numerical replay.

## One consequential tie

All 160 Direct choices tied at their maximum utility, commonly between
opposite appeal flags. Evidence had 72 ties. The [tie reader](smooth_tie.py)
separates identical ordered ballot lists from identical sets of duel
outcomes. The previous diagnostic used the stronger latter condition.
[One case](smooth_tie.json) fails that stronger condition. No case chose
against the route preference when an identical list of ballots with that
preferred route also maximized utility.

For Triples, group 375502, Appeal, six proposals attained 129730.
The earlier single ballot, zero-based index 1, released no appeal.
Three ballots at index 4 compute the same duel relation, enabling the
predicted appeal. Their calibrated Q values were .805362 and .825718,
against .761750 and .763119 for the submitted program. Switching this
choice would add .005452 and .007825 to the two eight-group Direct
means. The result retains the actual first maximizer. This ambiguity
does not affect the primary Live selection.

## Programs and limits

The [deployment reader](smooth_replay.py) uses the earlier all-state
integer VM check, restored bytes, independent tournament execution and
rational head and grade arithmetic. The [full results](smooth_replay.json)
cover 2,240 deployed program records and 4,320 grades. The largest score
error is below 1.88e−14. Vote cuts changed 51 behaviors, temporal cuts
32, sham and restoration none. All 2,491 Live slots were independently
bound into pilot instruction templates and scored at both caps. The
maximum for each installation uses privileged outcomes.

Mean Q on the adaptive schedule follows.

| Case | Original 16 | Exceptions 16 | Smoothing 16 | Both 16 | Both frozen 32 | Best frozen in hindsight | Fresh 32 | Conventional 32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Leader | .936709 | .937439 | .936774 | .937722 | .939542 | .944546 | .944550 | .946951 |
| Appeal | .881425 | .872267 | .880432 | .875444 | .888827 | .895122 | .918216 | .910279 |

The average wrong-duel count on this schedule fell from 56.25 to 55
on Leader but rose from 54.375 to 55.125 on Appeal. The Leader hindsight
gap to Fresh is only .00000423. Across every schedule and both changed
laws, the best-per-installation late mean remains below both cold means.
Keep and Invert matched conventional quality. Route lost by over .02
relative to the conventional projection in three schedule-case entries
at 16 and twelve at 32. The four schedules reuse the same eight groups.
These are empirical diagnostics with no independent confirmation or
population guarantee.
