# Inverting a four-stage priority line

The conventional solver receives rows of normalized replies. It uses no
history from other recipients. Old-rule protection and polarity belong
to the caller. It enumerates both changed families, including changes
that coincide with the old rule.

## Exact enumeration and its limits

There are 105 unordered perfect matchings and 16 orientations for each.
Every oriented final pair has ordered output on all repeated-wave
questions. A direct pair has ordered output on every question. Eliminate
unordered final matchings containing an impossible pair or needing more
than two delayed pairs. Each remaining matching has one bit of a
105-bit set.

Enumerate all 1,680 first stages. Fix an unordered third-stage edge
joining lanes i and j. The second stage either joined these lanes in
one of two directions, or used two distinct outside partners with
independent orientations. This gives 2 + 6×5×4 = 122 possibilities.
For each possibility compute both third-stage orders. Across the
whole search these are 5,738,880 local patterns before orientation.

For each endpoint the value it sends to the last stage must occur
either on its own lane in the reply or on the same final partner's lane.
Intersect the possible partner sets across questions and retain all
final matchings consistent with both endpoints. A matching may still be
wrong when values repeat. This filter only requires necessary conditions.

Choose the unassigned third-stage endpoint with fewest initial witnesses,
breaking ties by lane. Join each witness with all consistent partial
second-stage assignments, intersecting final matching sets. This covers
each possible triple once because each join fixes one unused pair and
the next endpoint is deterministic. Every second-stage wire is assigned
by completion. Recompute the previous and current third-stage values.
For every remaining final pair check both current values including
multiplicity, both orientations and the exact previous strict comparison.
Enumerate every admissible combination with zero or two delayed edges.

The native search stops conservatively at 100 million attempted joins,
one million completed triples or one million consistent programs by
default. A stop reports its cause and sets `complete` false. Counts and
class membership then cover only the enumerated subset. A missing
witness under a cap does not prove inconsistency. Work fields count
specific loops, including attempted joins, local row tests, final
pair tests and completed programs. They exclude allocation and other
housekeeping. Packed programs are four lane-code words and a delayed
lane mask. Each lane nibble has its partner index and a high-output
bit. The program digest uses little-endian 32-bit words in search order.

## Why class filtering is exact

Thresholding a priority at any of 1 through 7 turns min and max into
AND and OR. Represent a direct lane by its 256-bit truth table on binary
input masks. At a delayed comparison with incoming functions a and b,
the previous strict comparison is the OR over thresholds of the event
a AND NOT b. For each output store its default and alternate truth
tables and this binary event table. Collapse an impossible event to the
default alone. A zero previous wave reveals each default. Different
event tables have a separating binary previous wave. A triggered
comparison has distinct incoming functions, so a binary current wave
can expose the difference. Different alternates under the same trigger
also admit a witness. Thus equality of signatures is equivalent to
equality on every legal two-wave input. Longer endpoints depend only
on their last two waves.

`bank(rows)` returns one graph per class and a statistics dictionary.
Use `weights` in bank order. With equal prior masses on the two changed
families a simultaneous program has six times the mass of a program
with a specified delayed pair subset. The integer class weights are
6D + H for the class counts D and H. The smallest packed graph represents
each class and orders the bank. A complete bank can be filtered by
every subsequent normalized reply using `predict(graphs, queries)`
without changing surviving weights. Pass those graphs and weights to
`choose`. The solver's `solve(rows)` performs both steps.
`signature(g)` and `separate(g, h)` expose the exact equivalence check
and a binary query, or None if no difference exists.

## Choosing a program

For at most 64 surviving classes, rank by exact posterior agreement of
whole vectors on independent uniform permutation waves. Each program
has at most four previous switch states. For each program pair count
the joint previous states over 40,320 permutations. For each joint
state count matching current outputs over the same permutation set.
Multiply the counts and sum to integrate over all 1,625,702,400 inputs.
A single survivor needs no enumeration. Full pairwise agreement
identifies equivalence for this permutation-only outcome.

For larger banks rank on a seeded sample of at most 8,192 pairs, limiting
total program-pair evaluations to roughly 2²⁰. This reports
`ranking_exact` false and `primary_classes` null. Ties favor greater
class mass, then earlier bank order. Exact ranking refers to the supplied
bank and primary distribution. The best consistent representative can
still lose to an unrestricted predictor or a feasible inconsistent
program. No population or learning claim follows from this check.

## Analytic fixture

For adjacent sorting, use the eight singleton masks, their complements,
four masks containing a full adjacent pair and six masks with one bit
in each of two pairs. Repeat each wave. A crossing at stage one would
identify two singleton inputs with different required outputs. After
adjacent comparisons, a crossing of two high positions would identify
two singleton cases. Two lows give the same contradiction with
complements. For a low crossing a high, compare a full pair to one
bit in each affected pair. The two intermediate vectors differ only
by swapping those two wires. Hence every stage uses adjacent pairs.

The last orientation is forced. All previous orientations are free,
giving 4,096 direct programs and 24,576 with two delays. On permutation
waves they agree. A previous tie can expose up to two reversed input
pairs to a delayed switch, giving 11 distinct legal behaviors. A single
zero-prior and distinct-current probe forces each delayed input to be
already ordered. The resulting support has 4,096 direct and 6,144 delayed
programs with one behavior. The tests check both counts, fresh fixtures,
chronological filtering, binary separators, threshold evaluation,
caps and a direct Cartesian product check of ranking.

From the evidence directory with NumPy and a C++17 compiler run

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m unittest lanes.test_inverse
python -B -m lanes.inverse_fixtures | cmp - lanes/inverse_fixtures.json
```
