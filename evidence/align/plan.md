# How much of a phrase has the editor recognized?

D09 development. The [grouping test](../swatches/decision.md)
could be solved perfectly with an exact reference neighborhood.
Here a reading is the result of **many alternative alignments**
and is subject to fresh rounding error. A partial match can be
hidden for several ticks, then determine which future stroke
improves the score. Can paid experience teach the learner to build
several connected stages of this computation together?

This is a local simulation of continuous recognition in a shorthand
editor. Predict the score shown as each new stroke arrives.
There are no real words, input traces or external services.
In [local tiling](../phrases/plan.md) every glyph had to be covered
by a short tile. Here the same latent reference can match inputs
at arbitrary separations and many stages are simultaneously active.

## Public contract

There are ten stroke types 0..9. Each order resets the editor,
submits 12 strokes, then requests the 12 noisy signed scores in
one read. Cost 14 moves. Orders one and two are 12 repeats of
stroke 0, then 12 repeats of 1. Thereafter every word is legal.
No feedback during an order. Freeze at 16 orders (224 moves).
Buy through 32 (448 moves). Include repetitions and charge every
reset and read. Only public strokes, replies, prices and the
specification are available. All algorithms may use the known
distribution. No underlying pattern, nuisance draws, policy,
group, goal inputs or clean scores reach the investigator.

Each reference has eight ordered positions, each accepting two
different strokes. Positions can share some or all of their
accepted types. For each prefix report a nonnegative integer
multiplied by a common display sign, then add independent noise
of −1, 0, +1 with probabilities 1/4, 1/2, 1/4. No clipping.

* Keep scores 1 on current stroke 0 and 0 otherwise. Flip
  reverses that sign. Recode uses another stroke and either sign.
  This memoryless computation is the starting representation.
* Skip gives the greatest number of matched positions under
  a one-to-one order-preserving pairing of strokes to positions.
  Unused positions and strokes are free.
* Edit takes eight minus the minimum number of edits between
  any suffix ending **now** and an allowed reference string.
  The empty suffix is legal. Insertion, deletion and changing
  a symbol each cost one. Thus an intervening stroke can erase
  the value of a previous match. This requires carrying the
  alternative alignments forward even when the best score drops.

The two changed cases have identical opening replies, even
including the noise. A constant input matches as many copies as
are available up to its length, with no need to pay an insertion.
For example let every position accept 2 and 3. After eight twos
a 4 leaves Skip at eight and drops Edit to seven. A 4 alone
scores zero on both. The original head sees just the current
predicate. Test explicit witnesses within the paid length.
A zero-input-evidence sentinel and a deliberately wrong answer
check the scorer.

## Split and endpoints

Use eight paired groups g = 917300..917307. In NumPy default_rng(g)
draw eight integers in 0..44 with replacement, indexing the
lexicographically ordered unordered pairs of 0..9. Then draw
integers(1,10) for the recoded key, and 1−2*integers(2) for the
shared display sign of Recode and the two structural cases.
Use default_rng(g+100000) to draw integers(4,size=(32,12)).
A 0 gives −1, a 3 gives +1, otherwise zero. Couple by order and
position across all buyers and cases. No favorable redraws.

For each g use default_rng(g+200000) to draw 256 words of
length 22 by integers(10,size=(256,22)), then a random real
matrix of that shape. For columns after the first, copy the
previous stroke at entries below .20, in order from left to
right. Evaluate every tick against the noise-free display.
Quality is the fraction of exactly correct scores across 5,632
ticks. Also report whole words and last six ticks. Target .95.
One additional correct score per 16 strokes gives the .0625
useful margin against no growth. Keep the [earlier bounds,
harm and sham conventions](../conduit/plan.md). Reserve g+1000
for fresh recipients and g+2000 for late evidence. Neither
set is a confirmation or replication sample.

Deploy a single D01 program, without an alignment table indexed
by whole words. Its one output is an integer. Fit only the
display sign, by squared loss from scratch at each deadline,
positive on ties. Every frozen program stays byte-identical.
Also give each solver a separate fresh 32 fit. Allow five
single-thread CPU seconds and 512 MiB peak for each full buyer
and separately for each fit including head. A miss scores zero.
Charge all rejected attempts, compilation and deployment
separately where measured.

## Development decision

First check representability and behavioral collisions. Try
uniform, coverage, directed measurements and independent
conventional reconstruction. Include a fixed library, matched
random generation, pooled search, no growth, acquisition replay
and a privileged reference compiled through the same boundary.
Compare exact fits on feasible tiny cases and look for surviving
explanations on the actual tapes. Distinguish observational
ambiguity from search errors. A strong saturation at either
required budget ends superiority testing. Never use the judge
to pick a schedule for a learner win.

If there is headroom, learn how a partial path and evidence
from different experiments should change joint proposals of
compatible stages. Use purchased replies only, practice on
shorter references and hold out both full compositions.
Test edits that change the dependence on a previous state.
Report any supplied alignment grammar and gains from fitting
acceptance sets separately. Selecting a supplied complete law
does not establish invention. Allow at most two substantive
revisions to the learner on this source.
