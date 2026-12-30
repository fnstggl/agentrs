# Independent refinement bounds

These are retrospective diagnoses on exposed histories. Only the frozen
`prior-project` codes and the separate review reader for public words and
device semantics are used. No result is sent to a learner. Run from the
evidence directory.

```sh
python -m unittest splice.review.test_split_check
python -m splice.review.split_check
python -m splice.review.fiber_check
```

## Changing only the incoming-edge readout

For each original destination, pin its largest incoming edge to copy zero.
Enumerate all assignments of every remaining edge simultaneously. This gives
6,204 whole-graph assignments over 96 cases, versus 1,933 separate local
partitions. The objectives add over destinations. In a tie the smallest
global mask minimizes each local mask, giving the same companion score
as the local implementation. We count votes at both budgets, check early
equality on every incoming edge including unobserved edges, build each
winning transition table and run all paid and target words. Every edge
source is accessible from reset, so appending that edge supplies a nonempty
witness for its readout. Reset before the first event is never scored.
Every field of the 96 incoming-edge records reproduced.

| Readout or operation | Correct out of 6,144 |
| --- | ---: |
| Selected at 16, original head | 5,608 |
| Same operation, new 32-head | 5,628 |
| One copy per edge, new 32-head | 5,666 |
| Best binary partition preserving every early prediction, new 32-head | 5,677 |
| Best binary partition, new 32-head | 5,689 |
| Arbitrary bit at every incoming edge | 5,761 |
| Fresh projection at 32 | 5,893 |

Even arbitrary edge bits leave a 132-answer deficit. For one budget, adding
more copies per destination cannot improve the best majority partition.
Merge all parts that emit zero and all that emit one. Each union retains
its bit since all nonempty vote margins have the same sign convention
and empty parts contribute no votes. A union of only empty parts uses
the same global fallback. If all early bits equaled the parent, the same
argument preserves that property. An independent subset recursion tried
every number of parts and confirmed these single-budget optima. Across two
budgets, a part can have one of four bit pairs. The joint optimum rises
from 11,313 to 11,314 out of 12,288, entirely in copy case 4.

## A binary recurrent update is a larger class

Let each original edge update a bit by its own arbitrary unary Boolean
function. This permits two constant maps, identity and negation. A final
bit equals the last constant's value or the initial bit, toggled by the
parity of subsequent flips. Consequently word histories with the same
destination, order of last occurrences of edges, total parity vector, and
suffix parity vector after each last occurrence are inseparable by any
such refinement. This signature also characterizes universal equality
of the bit. Different parities are separated with just one flip. Different
edge sets can be separated by a single constant and different recency
orders by two opposite constants. Different suffix parities after a shared
last occurrence are separated by making that edge constant and flipping
one edge where the parities differ.

Relax the problem by assigning bits independently to distinct signatures
at each destination. A small subset-sum calculation lists possible counts
in one copy of the two early labels, the two added labels and the two
target labels among classes with votes. The complement gives the other
copy. Target-only classes can then independently choose the better copy.
For preservation, every used copy must agree with the parent's early
readout. This relaxation omits consistency on other histories and between
updates. Its upper bounds are 6,038 late and 5,959 late with preservation.
Neither excludes the fresh rival. A synthetic test has a common final edge
on all targets, giving at most 32/64, yet a toggle gets 64/64 late and
keeps every early prediction. The test never uses the measured panel to
choose a map.

## Sharp all-input size and majority criterion

Fix the base register B. A refinement must project to its state after
every event, with no restriction on how copies are updated within a
destination. Minimize the true device by grouping states having identical
outputs on every suffix, including the empty suffix. This is the usual
Moore equivalence, computed by refinement of output classes using their
successors. Write H for the resulting machine.

For each base state s let C(s) be the set of H classes reached paired
with s by **nonempty** histories. A product traversal starting after one
event obtains these sets. Each class in C(s) needs a distinct copy of s.
Otherwise two histories would end in the same refined state despite a
suffix on which their desired outputs differ. A distinguishing suffix may
be empty because both histories were already nonempty.

The initial occurrence of base zero is special. It can reuse a class in
C(0) exactly when that class has the same successor in H as the true reset
on every event. Such a class may have a different current output because
the empty input is outside the task. If no such class exists, reserve an
extra reset-only copy at zero. Define m(s) to be the size of C(s) plus
this one adjustment at zero. Then the minimum total number of reachable
refined states is the sum of m(s), and the minimum copies per base state
under a common cap is the largest m(s).

For sufficiency, make one state for each pair (s,c) and follow the product
transitions. When a dedicated reset is needed, use the true initial
successors for its first transition. Otherwise start in a compatible pair.
Every transition reaches one of the listed pairs. This realizes the
specified outputs on all nonempty words and attains both lower bounds.
At width two each pair can use a local bit, with the initial copy named
zero. Each edge then needs only a unary map, filled arbitrarily on unused
arguments. The construction includes constant devices and empty fibers.
A dedicated reset only occurs when its true class was absent at zero, so
the total never exceeds the ordinary product size, at most 16 here.

For an exact all-input solution, every measured occurrence of a pair has
the same true bit. A pair with any supporting visit therefore gets the
correct majority. If it has no visit, its required bit must equal the
global fallback, zero on ties. Additional copies cannot change this
necessity because a visit from a different true class cannot be merged
into that state. These conditions suffice by the product construction.
To require exactness at 32 and early preservation, also require the bit
from early visits, or their global fallback when absent, to equal the
parent's early bit at each nonempty pair. The initial-only copy has no
readout requirement. The reader checks the constructed transitions,
reachability and heads against these criteria.

| All nonempty words | iid3 | iid4 | copy | Total cases |
| --- | ---: | ---: | ---: | ---: |
| Binary copies with arbitrary head | 19 | 14 | 17 | 50 |
| Binary copies with 16-majority | 19 | 12 | 15 | 46 |
| Binary copies with 32-majority | 19 | 13 | 15 | 47 |
| Binary copies with 32-majority and early preservation | 19 | 12 | 14 | 45 |
| Up to 16 states with 32-majority | 22 | 16 | 19 | 57 |
| Up to 16 states with 32-majority and early preservation | 21 | 12 | 15 | 48 |

The minimum width was one for 44 cases, two for 6, three for 18 and four
for 28. Eighteen functions were constant on nonempty words. Ten cases
needed a reset-only node. Minimum total size ranged from one to sixteen.
The theorem addresses unrestricted positive word lengths. Failure of
all-input equivalence need not cause a single error on 64 sampled goals.
These bounds concern refinements of the selected base only. They say
nothing about learnability or direct replacement of that base.
