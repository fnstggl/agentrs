# Identification in thirteen experiments leaves no accuracy gain

D09 stays open. Retire this source for superiority before training.
The [timing design](instrument.md) identifies every declared production
system by lot 14. The known number of blocked handoffs actually lets
it stop one lot earlier. After testing ten boundaries a positive count
of zero proves a free line, three requires an obstruction on the last
handoff and four rules one out there. Forks resolve by lot nine up to
exchanging the two arms. Among these 60 cases, 12 reached one
behavioral class at nine, 38 at twelve and ten at thirteen. We still
bought all scheduled observations.

The alternative [pooled solver](solver.md) independently selected
the correct behavior on the same inputs. Thus even a flawless learner
could gain at most zero over this conventional competitor on the
primary instrument comparison. Both methods have human-supplied
knowledge of the family. The result concerns system identification
and experiment design only.

## Effects of measurement

Correct terminal times of 1,536 on blocked lines, with all 12 groups
included. Per-job column denominators are 12,288. Each early fit
also gives the frozen refit at 32 because every positive time fixes
the same orientation. Fresh 32 permits reconstruction.

| Pooled solver input | Terminal 16 | Jobs 16 | Terminal fresh 32 | Jobs fresh 32 |
| --- | ---: | ---: | ---: | ---: |
| Isolated pairs followed by dense | 1,077 | 10,927 | 1,411 | 11,929 |
| Dense | 1,338 | 11,689 | 1,517 | 12,228 |
| Disagreement | 1,500 | 12,179 | 1,536 | 12,288 |
| Timing probes | 1,536 | 12,288 | 1,536 | 12,288 |

Every other law reached 1,536 in all four designs with the pooled
fit at both caps. With installed topology only, the sign head achieved
105 correct on blocked lines, 3 on forks and 102 on reroutes. All 36
changed cases have [witness pairs](witness.json) with identical
installed time sequences but different target terminal times. Program
outputs on long workloads matched the worker simulation under the
true topology. A graph uses at most 160 nodes, 20 cells, 37,763
table entries and 115,901 serialized bytes here. A job adds at most
72 arrival ticks and 72 ticks of service along any path. The clock
and uncommitted arithmetic therefore stay in the bounds of the
positive-part tables through eight jobs.

No registered inverse was censored. Of the 12 blocked cases, 12
remained ambiguous after 16 under isolated pairs, ten under dense
purchases, two under disagreement and none under the instrument.
The surplus-work search on the first 16 changed none of the 21
challenged programs. An observed miss can reflect several consistent
systems. Exact counts refer to the supplied grammar, counting a
fork and its arm swap once. Ranking over sampled survivors is
heuristic. The number of consistent hypotheses does not measure
the expected loss on future jobs.

## Evidence

[Plan](plan.md) · [Survey](screen.md) · [Results](report.json) ·
[Independent reconstruction](review/departure_check.json).
The 240 histories cost 7,680 purchases, 46,080 job replies and
599,040 input integers. On 60 cases per design, buying took
0.74, 0.71, 5.54 and 0.83 CPU seconds for dense, isolated pairs,
disagreement and the instrument respectively. Structural locks took
4.15, 4.24, 4.94 and 6.84 seconds, plus 0.44 seconds for early
instrument counts. Grading includes the extra search diagnostics.
Times exclude process startup, file writes and independent checking.
No general claims about CPU savings, learned inquiry, portable
representations or later stages.

Use Python 3.12.14, NumPy 2.5.4 and a C++17 compiler from evidence.
Recover the original measurement arrays before replaying. For a
fresh run use a new folder. Matching ignores timing and process peaks.

```sh
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=$(mktemp -d)
export DEPARTURE_LIB="$d/libdeparture.so"
g++ -std=c++17 -O3 -shared -fPIC departure/solver.cpp -o "$DEPARTURE_LIB"
python -m unittest departure.test_clock departure.test_instrument departure.test_solver departure.test_identification departure.review.test_departure_check
python -m departure.witness | cmp - departure/witness.json
python -m departure.archive unpack "$d/observed"
python -m departure.report | cmp - departure/report.json
python -m departure.review.departure_check "$d/observed" | cmp - departure/review/departure_check.json
python -m departure.trial "$d/rebuilt"
python -m departure.archive match "$d/rebuilt"
```

The [next development comparison](../rollup/plan.md) studies whether
verified short programs help construct new intermediate computations
when a known chain of physical stages is unavailable.
