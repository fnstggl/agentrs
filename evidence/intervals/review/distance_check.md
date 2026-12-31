# Independent coverage check

From evidence, use the public fit tapes, paired locks and distance records.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m intervals.review.distance_check intervals/.cache/public intervals/.cache/distance
python -m unittest -v intervals.review.test_distance_check
```

There are no project imports. The reader reconstructs the 3,075-expression
ordering also used in the earlier slate review. It groups identical paid
signals and intersects possible Q signals at every reset for each P and
orientation. For each of the 12 wirings, the traversal carries a possible
A total and **two sets of viable trigger signals**. Previous B is A minus
the preceding signed gap. Consider both possible carries for A. Its new
total and the required gap fix the new B. A valid B carry must be zero
or its previous total. Each carry choice constrains one trigger by a
strict comparison with the correct threshold. When the previous total
is zero, both choices agree and the trigger stays unconstrained.

Inductively, each branch describes a Cartesian product of viable trigger
sets. Every program takes exactly one branch at each tick after merging
the indistinguishable zero-total choices. At log boundaries only the
numeric totals reset. At the end, each product permits simultaneous
retention of each parent trigger still in its respective set. This gives
the exact minimum on that branch. The checker visits every branch without
a work cap or incumbent pruning. Tiny synthetic cases compare with direct
enumeration of all four slots and both signs, exercise extreme thresholds
and check failures from altered or missing witnesses.

## Findings

All 480 histories matched. The 288 raw controls already fit. For every
structural history, including 43 exact parents, the receipt records the
original wiring index and distances in lexicographic wiring order. A null
entry means no solution. All 177 supplied nonempty witnesses executed
correctly at the recorded sign and cost. The other 1,611 wiring choices
in those non-exact cases were infeasible.

| Minimum arithmetic changes | 0 | 1 | 2 | 3 | 4 | Infeasible |
|---|---:|---:|---:|---:|---:|---:|
| Original wiring | 43 | 4 | 1 | 14 | 39 | 91 |
| Free wiring | 43 | 17 | 8 | 28 | 96 | 0 |

Of the 149 imperfect parents, four were covered by the single fallback,
one more had a fixed-wiring pair outside the shortlist and another 20
could reach distance two or less only through a wiring change. The
remaining 124 required three or four arithmetic changes. At 16 purchases
there were 79 imperfect parents. One could be corrected by a single
change, eight required rewiring to reach distance at most two and 70
required more than two changes even with free wiring.

The lone shortlist miss was dense group 2 Cascade at 32. Its unique
minimum in signed signal classes replaced P and Q. The parent cost was
491 with positive sign. Changing P alone gave 2,902 with negative sign,
and changing Q alone gave 2,909 with positive sign. Their stable ranks
among 1,593 alternative signals were 1,514 and 1,503 respectively. Together
they fit exactly with negative sign.

The check uses paid histories alone and assumes the archived parent
choices. It verifies their measured losses, identity of the reset
candidate list, basic work bounds, coverage of the recorded shortlists
and independent membership of the displayed witnesses. It does not
reconstruct every native pruning counter or elapsed time. Counts pool
related budgets and buyers and entail no statistical independence.
Arithmetic distance establishes paid reachability under this grammar.
It provides no fresh-input equivalence or learning guarantee. The
reviewer's related prior solver is separate from the distance kernel.
