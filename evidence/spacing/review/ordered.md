# Ordered marker challenger

This is an independent conventional acquisition and synthesis baseline for the
[spacing development screen](../plan.md). The solver uses the public scales,
balance, rules and permitted repeated queries. It receives only paid lines and
signed widths. All forty cases use the same algorithm and fresh buyer state.
The two core files were fixed before collecting these cases. The recipient
can use `ordered.Buyer().buy_with_stats(x,y)` on its own chronological
schedule and `ordered.solve_with_stats(x,y)` at 16 and 32. The latter
reconstructs from scratch. Both calls return an answer and a work record.
The sign is always fitted externally, so a negative plain font uses Keep.

## Evidence and interpretation

Each cell gives hits within one pixel, exact hits, and total absolute error
out of 1,024 long lines per case, shared across eight independent font draws.
The frozen column only refits the head on the 16-purchase program.

| Case | Fresh 16 | Frozen 32 | Fresh 32 | Glyphs at 16 / 32 |
| --- | --- | --- | --- | --- |
| Keep | 1024, 987, 37 | 1024, 987, 37 | 1024, 987, 37 | 1560 / 3031 |
| Flip | 1024, 987, 37 | 1024, 987, 37 | 1024, 987, 37 | 1560 / 3031 |
| Repeat | 1024, 947, 77 | 1024, 944, 80 | 1024, 944, 80 | 1749 / 3599 |
| Touch | 202, 192, 5720 | 207, 55, 5769 | 1024, 973, 51 | 1808 / 3564 |
| Fuse | 196, 173, 5070 | 209, 61, 5072 | 1024, 926, 98 | 1808 / 3693 |

At 16 the calibrated canonical support held 8 to 997 assignments for Touch
and 2,106 to 35,224 for Fuse. All sixteen early selections differed from
the source boundary relation. Singleton supports first appeared at 17 to
19 purchases for Touch and 20 to 22 for Fuse. At 32 all recovered laws
and directed pair relations agree with the source, up to using Keep with
a negative head for Flip. Comparing all 324 directed pairs suffices here.
Touch sums their hits and Fuse applies the same greedy suppression to the
same hits, so agreement follows at every length by induction. Equality
of the relation identifies left and right classes up to a common
renaming because all classes occur on both sides.

The fresh 32 fitted heads had maximum absolute error at most one on
**every** long-line count triple for each of the forty fonts. The checker
enumerates all lengths 24 through 48, bold counts 0 through length and
join counts 0 through length minus one, capped at zero for plain and
half length rounded down for Fuse. There are 925, 34,600 and 18,003
triples respectively for plain, unrestricted boundaries and Fuse. Each
triple uses the same fitted head and deployment rounding. This check
depends on the recovered relation and validates these particular fonts.
It supplies a conventional ceiling for the fresh 32 screen. Early learning
efficiency, other designs at 16, other draws and lower costs remain open.

## Inverse and design

After the two openings, group the 18 glyphs into nine disjoint pairs.
Present six normal copies of the first followed by ten of the second.
Let d and e indicate whether each glyph joins itself, and r denote
whether the ordered crossing matches.

* Touch gives 5d + 9e + r. The eight possible codes are distinct.
* Fuse gives 3d + 5e plus r only when both d and e vanish. Consuming
  the first member of a ten-glyph loop run by a crossing gives one
  crossing and four internal joins, leaving the same five total. A
  six-glyph loop run consumes its last glyph internally.
* Keep gives zero and Repeat gives fourteen. A structured profile cannot
  be constant. There are exactly six loops, so at least three marker
  pairs have no loops and some pair has at least one.

For fixed integer scales, changing the join count by one changes the
reported magnitude by at least two, even after rounding. The opening
and nine marker magnitudes restrict the integer scale and profile list.
A non-loop pair has at most one join, placing the maximum marker width
between 2A minus four and 2A. Keep ignores the unobservable C. Repeated
glyph calibration maximizes separation of the remaining profiles using
a collision statistic. This first list ignores some assignment
constraints. It is a design heuristic. A repeated non-loop at length
16 directly identifies A, and its bold version identifies A+B. Distinct
loop status can be separated at length 16 even with the opening's
seven-unit uncertainty in A. A loop separates C within each law. Across
Touch and Fuse, lengths 16 and 2 together separate the scales and laws.
Alternating two distinct glyphs isolates the baseline for Repeat.

There are 15 pairings of the six loop glyphs. Canonically assign their
three classes in order of first occurrence. Test marker crossings and
buy loop-only lines to isolate a pairing. Each pairing allows at most
12! / (2!)^6 = 7,484,400 balanced assignments of the remaining glyphs.
A native depth-first search discards incompatible marker crossings when
both endpoints become known. Filter the survivors on every other mixed
line by the exact join count. All remaining constraints are already
covered by the calibration or loop pairing. Each canonical assignment
has exactly six public-prior labelings. With a resolved profile this gives
the conditional support size for Touch and Fuse. Plain and Repeat never
need their unobserved edge assignments.

Design uses estimated reply entropy on 3,072 prospective loop lines or
1,536 general lines. At most 1,024 sampled compatible models represent
large supports. A disagreeing pair provides a fallback question. Bold
weight is available separately from boundary design. Choose it using
estimated worst extrapolation error over the extreme long-line counts
after a least-squares update. After a singleton, use the entire legal
count range for calibration. A loop prefix and an incompatible
non-loop suffix can realize any target join count for Touch or Fuse.
The early selection estimates expected one-pixel hits under the
conditional sample using 500 independently simulated lines stratified
by length and repetition, with random bold counts. This is a noisy
in-search estimate. Only the selected program is deployed.

## Work and limits

The run used 1,280 resets, answers and lines, including the openings,
and 16,918 glyph and weight settings. Acquisition, port calls, commitments
and fresh fits together used 8.60 process seconds on this machine,
at most 1.01 per trajectory. The clock excludes later grading. The
native bank reserves up to 134,719,200 bytes per full enumeration.
Views, copying and Python or NumPy overhead can increase memory.
Acquisition and independent solves together attempted 20,504,361 native
assignment extensions for Touch and 127,424,592 for Fuse, respectively
checking 12,217,335 and 37,070,676 crossing constraints. Native menu
and simulation forecasts numbered 32,943,076 and 58,464,256.
The records separately give candidate counts, cache hits, filtering
and menu or simulation work. They do not count every scalar operation,
intermediate allocation or profile rejected in Python. Timings are
machine-dependent measurements.

The solver requires its marker schedule. It uses a fresh per-font cache
only for acquisition and enumerates afresh for both locked choices.
It does not promise a full posterior in a fixed number of questions.
If a profile remains unresolved at a requested selection, it tries
the first one and reports that the profile was unresolved. It can
fail if that profile has no feasible assignment. An off-loop probe
before pairing resolution falls outside this scheduling contract.
No such failure or unresolved selection occurred here. Menu search
and medoid ranking have no optimality guarantee. Reproducible choices
can depend on NumPy sampling and floating-point tie resolution. The
host, graph builder, D01 implementation, fitted head and scores use
the shared public modules. The same bytes run scalar and batched and
their features are checked against direct counts. The saved digest
chain permits reproducible replay. It does not attest to external
chronology. The author of this conventional solver also ran it. This
development evidence provides no independent approval or learned claim.

## Replay

From the evidence directory in an environment with NumPy and C++17,
use a new output directory. The supplied lock and grade files have no
clock fields. The time file will vary.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export SPACING_RIVAL_LIB="$(mktemp -d)/ordered.so"
g++ -std=c++17 -O3 -Wall -Wextra -pedantic -fPIC -shared spacing/review/ordered.cpp -o "$SPACING_RIVAL_LIB"
python -m unittest spacing.review.test_ordered
out=$(mktemp -d)
python -m spacing.review.ordered_panel lock "$out"
python -m spacing.review.ordered_panel grade "$out"
cmp "$out/ordered_locks.json" spacing/review/ordered_locks.json
cmp "$out/ordered_grades.json" spacing/review/ordered_grades.json
```

The lock file contains all 40 signed transcripts, work at each
decision, prefix commitments computed before receiving each answer,
both selections and program digests. The separate grade step runs
after all selections and saves the three grades, head values,
forecast digests and count checks for each case. JSON fields `paid`
and `held` use the three table metrics in that order.
