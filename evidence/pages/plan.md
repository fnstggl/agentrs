# Predicting page breaks after a style change

D09 development. On the [median filter](../despike/decision.md)
the best conventional procedures recovered complete programs.
In the receiver study fitting on the same observations used for
selection rejected every donor. Holding out observations gave a
better signal but failed on misleading transfers. Can experience
predict the effect of installing a group on future breaks, given
how the group fared on separately withheld orders?

Use a local simulation of a paginated report. The task is to
forecast the break markers a legacy formatter inserts before
each block. A single early mistake changes future line counts,
the page header and which later decisions are informative.
This differs from a finite window of unchanging relative ages.
No text, file access, real reports or external application.

## Orders

Each new order starts an empty page of 12 lines. Submit six
blocks then request all six break bits. Encode style i in 0..27
and height h in 1..8 as 8i+h−1. Each block costs one style,
one height and one placement, plus one reset and one report
per order. Twenty primitive moves. First order six zeros,
second six sevens. Thereafter all sequences are legal.
Use 16 orders to commit, 32 for later fitting. No feedback
within an order. A buyer gets the above contract, prior, its
ordered inputs, paid replies and its own random tape. No
installation identifier, true partition, noise tape or goals.

A page has used height u. A block incurs a possible four-line
gap if and only if the page is nonempty. The displayed raw bit
is 1 when u + gap + h exceeds 12. In that case begin a new
page and set u to h, discarding the gap. Otherwise add h and
the gap to u. The first block on the new page is its header.

* Keep never requires a gap. Reverse changes only the coding.
* Marker requires a gap before style b.
* Neighbor requires a gap when the incoming style belongs to
  a different group from the immediately preceding block.
* Header compares to the first block on the current page.

The nonempty condition applies to every gap. The last three
rules may reverse every raw bit. Flip each displayed reading
independently with probability .05. No noise enters state.
Neighbor and Header share the same four sets of seven styles.

Use numpy.random.default_rng(g) for g=1221600..1221607.
Draw b by integers(1,28), the reversal by integers(2), then
permutation(28) in four consecutive groups of seven.
Use default_rng([33079,g]).random((32,6)) < .05 for all
matched observations. Replaying never buys another response.
Reserve g+1000 and g+2000 for separate reuse and late tests.
No development groups in training or confirmation.

## Quality and work

Use default_rng([33080,g]) to draw independent block streams by
integers(224,size=(128,24)). Then draw another such array,
then random((128,24)). On the second array where this last
entry is below .60 copy the previous emitted style while
keeping the new height. Skip that change in column zero.
Score both from empty on 23 noninitial positions per stream,
5,888 exact clean bits, weighting equally. The first position
always opens without a break and is excluded prospectively.
Report each type separately. Goal .90. A gain of 1/23 over
no growth saves one wrong marker per scored document.
Harm limit .02. Eight paired groups, two-sided simultaneous
95 percent bounds for at most 50,000 development comparisons.
Never promote on this small screen.

A release must be one D01 program from blocks to raw bits.
No answer table over pages or paths. Fit one reversal bit
from scratch minimizing paid mismatches with ties retaining
the feature. Freeze graph bytes at 16, refit on all 32,
and separately build new graphs on 32 for every competitor.
Five CPU seconds for buying all 32, five per fitted release,
one CPU thread, 512 MiB resident. Score zero for a miss.
Include training, verification and grading costs separately.

## Conventional screening

Supply the model families to every conventional competitor.
Use specs [mode,b,groups] with Python ints. Mode 0 uses b=0,
groups=[] and no gap. Mode 1 uses b in 1..27, groups=[].
Modes 2 and 3 implement Neighbor and Header respectively,
b=0, groups the four sorted lists of seven, sorted in
lexicographic order. A buyer(ask) returns a dictionary with
x,y,events. Each call asks a Python list of six ints and gets
a list of six ints. Commit forecast to events before asking,
with n the zero-based order, before the lowercase SHA256 of
compact sorted-key JSON [x,y,word] before the reply and forecast
a six-entry list. solve(x,y) returns a pair of spec and
JSON-compatible work, on arbitrary public 16 or 32 prefixes.

Screen fixed random, coverage, direct comparisons and feedback
buyers. Include exact enumeration of all simple alternatives,
grouped likelihood search with fresh restarts, matched random
and fixed construction, a distinct solver, a small exact
instance and all eligible stronger competition. Identity is
separate. Retire if an ordinary comparison reaches ceiling.
If room remains, train a common procedure on shorter partitions
and different gap costs to predict the future return of grouping
decisions, with paired held evidence. Give no invention credit
for fitting a supplied template. Check permitted interventions,
late evidence, reuse, misleading fragments and sequential
service. At most two substantive revisions on this source.
