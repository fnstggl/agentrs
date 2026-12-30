# Independent routing and observability checks

Run from the evidence directory.

```sh
python -m unittest shuttle.review.test_routing_check
python -m shuttle.review.routing_check | cmp - shuttle/review/routing_check.json
python -m shuttle.review.range_check | cmp - shuttle/review/range_check.json
```

There are eight groups of three related development mechanisms each.
The two fixed installation controls are shared and checked once each.
This review covers public reference behavior and structural feasibility.
It does not assess acquisition policies, identify hidden pilots or support
a learning claim.

## Execution and calibration

The reader propagates sets of inputs through the serialized D01 opcodes.
Each wire partitions the Boolean cube by its possible values. It verifies
loading all 256 masks, then every press on every possible mark and latch
configuration. Across 26 compiled instances this checks 26,112
state-and-button pairs. Correct reset and a correct transition with the
new output imply agreement by induction at every length accepted by the
adapter. The reader also checks the published program hashes and shortest
contrasts in [calibration.json](../calibration.json). A corruption test
changes the emitted value to the old mark at position zero.

The fixed installation and its recoding have identical bytes. After
calibration the heads are respectively (0,1) and (1,0). A change in coding
has no effect on any compiled rule. On each of the eight groups a common
diagnostic schedule uses the opening, one installation contrast, four
one-mark experiments and one complementary pair. The nine runs are
chosen **with mechanism knowledge** to certify observability, then
repeated in order to 16 and 32. A short word is padded on the right
with zeros and its reading taken at the indicated press. The JSON
records the load and unpadded word. Each of the fixed controls instead
repeats the opening and an installation probe. Across the 26 ports
the reader checks 832 paid resets, 6,656 load bits, 3,328 presses and
3,328 readings. Repetition is fully charged. Trial 33 is rejected.
The symbolic checks and diagnostic design are separate offline work.

For the 24 grouped devices the JSON records the number of incorrect
scalar replies on these same receipts after a fresh majority fit at
16 and 32, for each of the three named graphs and the installation.
Only the matching graph fits perfectly. A named competitor failing
does not by itself exclude other graphs.

## Why no plain permutation and two-bit head can fit

Every plain graph emits zero on the empty load and one on the fully
marked load. The opening forces both fitted bits even if any binary
readout of the raw bit were allowed. After removing the code, a plain
graph must read one input coordinate s(w) for each press word w.
Set s(empty) = 0. The equations

```text
P[x][s(v)] = s(xv)
```

must be single-valued and injective for each button x. This criterion
also suffices when every mask response is a projection and the word
set contains all tails. Complete each partial injection arbitrarily
to a permutation, then use induction on length.

In every memory case the reader finds two incompatible equations.
One positive reading on a one-hot mask forces the source index of
its word. At most four such measurements force both equations. In
every load case two complementary masks have equal responses on one
word. A selection determined by the buttons alone must give opposite
responses, so this also excludes **any** memory rule. The following
are the first impossible horizons against the whole plain family.
All shorter horizons admit a simultaneous permutation completion.

| Development group | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Memory | 4 | 3 | 2 | 2 | 2 | 2 | 2 | 3 |
| Load | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |

For example, in group 0 the words 121 and 200 both force source 5.
Prepending 1 produces sources 4 and 1. There is no possible value
for P[1][5] satisfying both. This is a failure of a shared rule even
though each individual response is a selection of one input bit.

## Full four-press support

[range_check.py](range_check.py) tests identifiability assuming every
possible four-press trial. That means 256 × 81 = 20,736 trials per
source, with all shorter answers obtained as prefixes. This is a
mathematical ceiling. It supplies no additional observations to a buyer.
All 24 sources and both controls admit **exactly one named rule** within
the stated family at this horizon. No full-coverage ambiguity occurs
in these groups. The result depends on the family and the horizon.

Let V(w,u) denote the uncoded last mark on load u, including
V(empty,u) = u mod 2. For a graph without a latch, a candidate motion
M for button x must obey

```text
V(xv,u) = V(v,M(u))
```

for every u and every v of length at most three. These equalities
suffice by induction and factor by button. Enumerate one permutation
per button at a time, considering all eight possible gates on the
special button. To test edge P[d] = j, use a singleton at j or its
complement, whichever disables reversal. The result must be the same
pattern at d. With reversal enabled use a singleton or complement at
d which must move to j. The reader compares all suffix answers for
these patterns, enumerates every remaining bijection and checks all
loads before combining buttons. This filtering is necessary even for
a gate at the source or destination.

A memory graph always selects one coordinate for any word. Write
s0 and s1 for its selected inputs with the latch initially clear
and set. Full measurements determine s0 through four presses.
For each ordered special and trigger choice, enumerate trigger
permutations T. On suffixes v of length at most three containing
no special press, the latch has no effect and T[s0(v)] = s0(trigger v)
is forced. For each completion, all s1(v) through length three are
then forced by T[s1(v)] = s0(trigger v). Require s1(empty) = 0.
With initial latch set, the trigger toggles back, so also require
T[s0(v)] = s1(trigger v) through suffix length two. Both other buttons
preserve the latch. For each of them constrain its ordinary permutation
on s0(v) through suffix length three. Constrain its action on s1(v)
through suffix length two, reversing the equation for the special
button. Every remaining completion is sufficient by induction on both
latch states. The reader replays every returned rule on all masks.
Work counters track trigger completions, static or gated permutations
after filtering and individual load comparisons in the final filter.
They omit preprocessing and enumeration overhead.

A separate unit fixture includes an involution as button 2 and two
identical unit shifts. Only positions 0 through 5 occur as sources of
suffixes of length at most three. Eight ordinary routings share all
four-press answers. Each has eleven names including invisible memory
and load controls on the involution. Swapping entries 6 and 7 of the
first shift can change the last answer of both a five-press and a
twelve-press journey. This fixture tests sensitivity to ambiguity and
is excluded from all development counts.
