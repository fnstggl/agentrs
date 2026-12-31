# Cold conditioning for the local receiver

This is a conventional D09 development competitor. It uses the complete
public guard grammar, the signed purchases and the public goal law.
It receives no generator index, truth table from a task or held-out sheet.
Only the selected model goes to the deployment compiler.

From the evidence directory, with a writable local library path, run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export RECEIVER_LIB="$PWD/receiver/.cache/libreceiver.so"
export RECEIVER_DIVERSITY_LIB="$PWD/receiver/.cache/libdiversity.so"
mkdir -p receiver/.cache
g++ -std=c++17 -O3 -march=native -fPIC -shared receiver/review/solver.cpp -o "$RECEIVER_LIB"
g++ -std=c++17 -O3 -march=native -fPIC -shared receiver/review/diversity.cpp -o "$RECEIVER_DIVERSITY_LIB"
python -m unittest receiver.review.test_solver
```

Use `solver.Posterior()`, `append(word,bit)` for both openings and each paid
answer, `propose()` for a word and receipt, `fit(scale=1)` for the model and
receipt. Standalone `solver.fit(x,y,scale=1)` replays the observations.
Every decision rebuilds conditioning. The two openings identify the output
reversal and isolate Route. A route probe is determined already. The solver
buys a fresh direct question in this case. The fitted reversal is zero or
one in `sign`. Compatibility is checked at decision time. A mismatch between
later observations and a frozen deployed model still needs the ordinary
fresh reversal fit at the later budget.

## Exact support and information acquisition

There are C(8,6)·15·64 = 26,880 guards. Every distinct signed pair in a
guard is a minimal sufficient conjunction. To force the function true
one must force a pair because the variables of the three pairs are disjoint.
Thus distinct signed matchings yield distinct functions. All occur with
equal prior mass. Each guard covers 148 of the 256 Boolean inputs.

Let x = F(p,q), z = F(s,q), y = F(q,s). For each of eight choices of the
three flags on q, either other patch supplies 32 combinations of its flags
and its two equality bits independently. The 256 direct questions and
8,192 forks exhaust structural predictions for these probe shapes.
Given one mode, maintain disjoint approval sets attached to eligibility
sets, starting with the entire Cartesian product. A direct observation
only intersects the approval set. For fork reply r before reversal,

* A(x)=1 requires A(y)=1−r with eligibility unrestricted.
* A(x)=0 and A(z)=0 require r=0, also unrestricted.
* A(x)=0 and A(z)=1 require D(x)=r in Latch or D(x)D(z)=r in Recheck.

These partitions are exhaustive and need no rejection sampling. Merge
identical D sets within each mode by unioning their disjoint approval
sets. Counts are products of set sizes summed over these rectangles.
`count` and `by_mode` refer to compatible structural triples. `complete`
in the solver receipt refers to support conditioning only. Worst case
space per mode is bounded by 26,880 disjoint nonempty approval sets
with two 26,880-bit masks per rectangle plus construction workspace.
No support truncation or inference timeout is used.

On each rectangle the count voting one is

    |A(x) and not A(y)| · |D|
    + |not A(x) and A(z)| · |D(x) and (Latch or D(z))|.

Here a literal inside bars restricts the corresponding set in that
rectangle. The five cases have equal prior. In units of 1/(10·26,880²),
each compatible oriented structural triple has mass one and the compatible
fixed-sign linear case has mass 2·26,880². Route has mass 26,880² after
its reversal is fixed. On an all-quiet unsigned linear transcript the
linear case retains at least half the posterior and optimizes predictive
bit agreement pointwise. The buyer continues ranking experimental splits
while compatible structural models remain. It chooses the unused question
closest to a half split of the exact aggregate mass. Ties prefer direct
questions then smaller canonical codes. The signed probability of reply
one is `one_units / prior_units`. Uniform actions over raw metadata are
unnecessary because aliases have identical predictions.

## Approximate single-program decision

On every goal shape all structural commits and rejection decisions are
independent of the proposed display values. Conditional on the metadata,
two predictions agree exactly when they select the same final ID, or
with probability one half when their final IDs differ. Every goal reaches
a committed nonroot ID. Therefore the conditional expected score is
½ + ½·P(same final ID). The implementation integrates all values exactly.

For nonquiet structural evidence the native solver draws up to 2,048
times scale distinct compatible triples uniformly without replacement
by integer rank, using all if fewer remain. It simulates 512 independent
metadata arrays per public template using a fixed independent pseudorandom
stream. It ranks the sampled triples by summed votes for their terminal
IDs and tries mode flips and every one-clause replacement around the best
4 times scale solutions. Stop after four rounds or the first round with
unchanged winner, skipping refinement on exhaustively sampled support.
Refinements must pass every paid measurement. An additional set of up to
1,024 times scale posterior triples and 256 new arrays per template gives
a separate check. The in-search `estimate` can be optimistic.
Neither it nor `check` is a held-out grade or a certified optimum.
Scale 1 through 4 increases posterior and local search work. The number
of metadata arrays is fixed. Counters include intersections in packed
word positions, proposal attempts, duplicates, failed paid checks,
simulation executions, deliveries and random draws. CPU nanoseconds
include Python decision work and any first native initialization on
that call. No timing claim follows from synthetic tests.

## What a short experiment cannot resolve

For a fixed q-flag block define sets over the 32 current contexts

    E = (not A) and D
    R = A for Latch, A and D for Recheck
    U = not A for Latch, E for Recheck.

E starts a pending denial, R accepts a pending retry, U keeps a pending
retry alive without accepting. A is read directly. The positive retry
answers conditional on initial denial form the rectangle E × R. If this
rectangle is empty, there is no observable pending success anywhere in
that block. The parent of a stale proposal is already committed and
cannot become current again. In this case all three retry sets can be
discarded. Otherwise projection of the rectangle recovers E and R.
Short signature equality follows exactly from equality of A and these
rectangles. In four deliveries, a pending denial must be preceded by a
commit, then followed by a change of current revision and a retry to
expose an acceptance. No intervening denied retry can also be observed.

All-history equality additionally requires equal U on each nonempty
block. Sufficiency follows by tracking common committed IDs, current
metadata, displayed value and pending status on blocks where a future
success is possible. For necessity, commit p, deny q on E, commit a
child s of p, retry q in a context differing on U, commit a child t of
s and retry q in R. Since A is fixed and the differing context has A=0,
this separates the two policies. Give q value one and all other patches
value zero. Each other patch can independently realize any desired
current context with respect to q. The second fresh template can thus
expose a difference invisible to every four-delivery question.

`solver.signature(model, full=False)` and `full=True` implement these
unsigned comparisons. `diversity.counts(x,y,cap=1000000)` reuses the same
conditioning and sorts exact signatures within each compatible A. Given
equal E and R, there are at most two distinct U behaviors across modes.
`direct`, `probes` and `full` count structural responses at each resolution.
`split` counts probe classes with two full behaviors and `split_mass` counts
triples in those classes. `largest` is the largest probe class. Control
compatibility is separate. Above cap the helper returns early without
scanning any triples and marks unavailable counts null.

The synthetic witness in the tests has approval equal to the OR of
three matches where both patches assert final, manual or urgent. Flip
only the proposal final literal for D. On proposed final=0 D includes
A, on proposed final=1 D lies inside A. Thus every short probe agrees
between modes. The six-event witness distinguishes them. The tests
also independently enumerate all guards, compare all 8,448 vote
counts after a mixed transcript and exercise the early cap.

Even without aliases, after 14 binary replies exact recovery of uniform
A is bounded by 2¹⁴/26,880. After 30, uniform triple recovery is bounded
by 2³⁰/(2·26,880²). These counting bounds concern latent identities.
Predictive accuracy on fresh histories may be much higher.
