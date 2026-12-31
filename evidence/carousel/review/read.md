# Carousel readback and observability

Internal D09 development audit. Eight groups share response boards, offsets and goal
words across changed laws and repeated schedules. Use groups as the sampling units.
This readback makes no promotion or external review claim.

## Execution

From the evidence root with the project environment. The two shared objects are
private temporary build products. The readers import the common graph interpreter
and batch runner. Their mechanics, graph construction, trajectories, support counts,
calibration and decisions use separate implementations.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=$(mktemp -d)
export CAROUSEL_READ_COLUMN=$d/column.so CAROUSEL_READ_FACTOR=$d/factor.so
c++ -O3 -std=c++17 -shared -fPIC carousel/review/read_column.cpp -o "$CAROUSEL_READ_COLUMN"
c++ -O3 -std=c++17 -shared -fPIC carousel/review/read_factor.cpp -o "$CAROUSEL_READ_FACTOR"
python -B -m unittest carousel.review.test_read carousel.test_source
python -B -m carousel.review.read_limits | cmp - carousel/review/read_limits.json
python -B -m carousel.review.read_motion plain pulse pairs mixed | cmp - carousel/review/read_fixed.json
python -B -m carousel.review.read_genie | cmp - carousel/review/read_genie.json
python -B -m carousel.review.read_grade base-plain base-pulse base-pairs base-mixed | cmp - carousel/review/read_base.json
python -B -m carousel.review.read_grade base-single base-rival challenge-rival challenge-single challenge-plain challenge-pulse challenge-pairs challenge-mixed | cmp - carousel/review/read_more.json
python -B -m carousel.review.read_factor | cmp - carousel/review/read_factor.json
python -B -m carousel.review.read_picker | cmp - carousel/review/read_picker.json
```

## Identification and delay

Write C for site counts. For successive readings, W(j+1)−W(j) = C(j+4)−C(j)
modulo the *site index* 13. Stepping by four visits every site and the known
sum of six fixes the additive constant. A single nonzero pulse at the end has
ordered landing sites in disjoint or touching ranges, treating site 12 as −1.
Hence the full set of sensors recovers its response column for Direct and Dwell.
Any twelve suffice since the readings sum to 24. All 78 choices of eleven
sites have collisions in the 729-column enumeration. This is a lower bound
for fixed sites on that experiment alone. In Direct, padding a single pulse
with zeros also works on longer goals. Thus exact behavior identifies the
whole table. With a uniform table, known Direct law and shift, at most
7^14 / 3^42 of tables can be exactly identified by 16 orders. This counts
decision-tree leaves after the openers. It places no such restriction on
the fraction of individual jobs forecast correctly.

For the same table, the first coincidence of free proposals distinguishes
Yield from both other laws. Replacing a duplicate multiset by distinct old
sites changes occupancy even if some new sites now coincide. Some sensor
sees this. Leading zeros pad any shorter intervention. At first contact
Dwell and Direct still agree. They coincide on every five-tick probe if
contact cannot occur by tick four. To check necessity, read_limits.py
tests every single column enabling contact by four and finds a separating
word using only that column by five. All remaining columns are nondecreasing
since an adjacent decrease creates a collision within two repeats. Between
any pair of movers the remaining increments of separation are 0, 1 or 2.
A reachable contact therefore needs at most two distinct columns, one per
positive increment, with repetitions. Each offending pair also separates
Dwell and Direct by five in finite enumeration. Remaining valid subsets
contain no forbidden pair. Count length-seven assignments using all n
chosen nonconstant columns and any of the three constants by inclusion
and exclusion. The counts are 2,139,743 boards with all laws identical
through five and 3,084,666 with Direct and Dwell identical through five,
out of 3^42. These counts fix one common board across laws.

A delayed example with all nonzero commands equal to (−1,−1,−1,1,1,1)
first reveals Yield by tick eight and Dwell by nine at site 1. Given this
board, known offset and equal prior over the three laws, all five-tick
histories have identical likelihood. Voting independently on every goal
gives optimal average accuracy 149315777389 / 167503724544, about .89142.
The calculation sums over all zero versus nonzero command patterns with
weights 1 and 7, all sensor addresses and the two lengths equally. This is
a conditional witness on a rare board. The separate two-mover intervention
in read_limits.causal has identical labelled positions before the last
command, differing hold flags and distinct Dwell outputs 3 and 2 only
when the sensor is moved from site 0 to 1. It excludes a position-only
Markov realization that must maintain the true labelled positions.

## How much can another observation help?

The conditional oracle grants the law, offset and six columns of the
actual table. Under independent uniform ternary entries, proposals for
the seventh column are equiprobable after filtering by the exact public
prefix. This holds for adaptive orders if actions depend only on public
observations and independent randomness. Matching replies reproduce the
same conditional probabilities of those actions. Treat the public group
index solely as an examiner identifier. Assume independent goal generation,
no access to generator seeds or other tapes, and apply this calculation to
changed laws only.

For each field word, fixed averages the best vote over uniform choices of
the hidden column. Directed hides the command with greatest use count in
the word divided by one plus its number of paid orders, breaking ties by
smallest index. Each gives the best conditional per-word accuracy of a
predictor granted this information. For a frozen feature with one later
offset, shared groups the goals into the 128 disjoint consecutive pairs
within length. Use the same rule with summed use counts across each pair.
The feature difference is fixed. Both forecasts can be right only if it
matches the true difference modulo seven. If the most common difference
has fraction p over compatible columns, expected pair hits are at most
1+p even allowing a separate clairvoyant offset for each pair. Thus
shared bounds mean accuracy by (1+p)/2 averaged across pairs. Use the
16 prefix for a body frozen there and recalibrated at 32. Directed at 32
instead grants a fresh decision on all 32 orders.

Each bound conditions on the stated revealed columns and history for that
word or pair. Oracles for different words cannot combine their revelations.
These bounds hold in posterior expectation with the stated information.
The averages across different revealed values and groups estimate prior
means. A realized held score may exceed the corresponding sample estimate.
The seven support sizes count one-column alternatives with the other six
fixed. They multiply to a joint count only with separated unary constraints.

## Acquisition and outcomes

Recomputed the four fixed designs including rejection and random draw
order. The same_law_counts field counts ties of *different* laws on a
common board and fixed tape, once per group. Only Pulse at 16 has ties,
one Direct/Dwell and one Yield/Dwell. All six policies have paid response,
order-seal, tariff and cost checks. Single's action selection is outside
this reader. Rival used 1,200 choices after the openers. Reuse by normalized
prefix leaves 689 distinct actions to recompute. The reader checks every
384-draw posterior forecast, candidate address eligibility, selected command,
serial tie, seal and work counter, including 4,762,992 menu addresses before
repeat exclusions.

Rebuild the command-factor graph over columns numbered in base three.
Form unary subsets and binary tables, eliminate one key at a time with
at most two neighbors and back-sample from the stored separators. Each
nonempty separator conditions on at least one key and counts at most
729^6 assignments in an unsigned 64-bit cell. Whole component totals and
products use Python integers. Compare recorded double masses to those
counts within relative 1e−13. Draw and entropy order use the same MT19937
conventions and score tolerances. The masses treat each changed law as
equally probable and every table as equiprobable. Literal bypass is a
separate convention.

For Base and Challenge, rebuild byte layout, digest, resource charge and
input prefix for every release. Compare every tick for each distinct body
within a tape against the common batch evaluator, and states on first and
last rows against the scalar interpreter. Recompute smallest maximizing
offset, fresh predictions, lengths, eligibility and the charged quality.
The totals vectors give hits, perfect cases, exact law and table, matching
law, and incorrect offset respectively. Each cell pools eight groups,
2,048 goal readings. Timing and peak memory are supplied telemetry.
Checking seals and bills cannot prove process isolation, wall time or
that a logged choice really preceded a response. The general stochastic
search is checked at its released decisions and recorded minima. Its
random path, forecast ensemble and optimizer are outside this readback.

Across both fit deadlines the Challenge reader checks 192 literal bypasses
and 72 general fallbacks. For the other 216 decisions it reproduces the
three exact-law counts, all 768 samples per fit, the agreement medoid over
1,024 synthetic goals, least-offset filter, 113,050 edit trials, split
scores and final projection. No high-width approximation was required.
Only 15 of the 216 had one compatible table and law. Projection replaced
the sampled medoid 134 times and left paid errors in 125. The paid head
still matched the known calibration. Projection explicitly trades paid
consistency for agreement on unseen synthetic jobs. The best sampled
medoid and the local repair have no global optimality guarantee.

At Rival 32 only 12 of the 24 changed cases had unique joint support,
four Direct, one Yield and seven Dwell. The largest remaining support
was 6,129. With the 16-order bodies, the adjacent-pair conditional
bounds averaged .697921, .738785 and .703820 respectively. These are
development sensitivity diagnostics for the exact stated prior.
