# Which new swatch can join the current group?

D09 development. A [trail](../plotter/decision.md) could
be calibrated in groups because two reference movements
were enough to give every key a coordinate. It was still
necessary to combine the possibilities across groups.
Can a learner propose several consistent bindings together
when local matches are nontransitive and **the rule for
choosing a reference changes the next comparison**?

The application is a local simulation of a style editor.
A client wants to predict when importing a sequence of
swatches will split the sequence into new groups. A swatch
has six binary attributes. The 64 anonymous swatches use
each pattern once. Their names reveal none of the attributes.
Predictions require comparison to a possibly changing
representative. The earlier [preview simulation](../residency/plan.md)
tracked storage and exact key hits. There is no capacity,
eviction or cache here. Two swatches can both belong to the
same run and differ in four attributes.

## Laws

Reset to no representative. A swatch joins if it differs
from the representative in at most two attributes. A swatch
that does not join starts a new group with itself as
representative. In particular the first report is zero.
Report one on joining. Output orientation may be reversed.

* Anchor keeps the first swatch until a new group starts.
* Consensus, on a join, takes the attribute-wise majority
  of the current representative, the immediately preceding
  swatch and the new one. Use this new representative at the
  following step. Always remember the actual previous swatch.

Keep tests equality with the previous swatch. Flip reverses
the same bit. Recode tests equality two steps back with
a possible reversal. Missing swatches never compare equal.
Neither lag can predict the two changed laws on all inputs.
With underlying patterns 0,3,3,15 the changed devices give
0110 and 0111 respectively. A repetition is no new
information about the pairwise distances but can change
the next comparison under Consensus. With just 0,3,15,
the last swatch would start a new group on both devices.
Change only the first swatch to 12 on that three-item
test to make the initial transition a miss. That changes
the comparison at the third position even though no lag
equality feature distinguishes the inputs.

## Intervention and deployment

Each order resets the editor, supplies 32 keys then reads
the 32 reported bits. All scripts of this length are legal
after two mandatory orders repeating key 0 then key 1.
Choose subsequent scripts adaptively with no within-script
feedback. Count every key, reset and read. Pay 544 moves
through order 16 and 1,088 through 32. No reply by 16
primitive moves. No reports from other buyers, attributes,
current representatives, hidden law or goal inputs enter
the learner. Every reported bit is accurate after orientation.

Development groups g = 825600..825607. Use NumPy default_rng(g)
to draw a permutation of integers 0..63. Bit j of the value
assigned to a key is attribute j, low bit first. Then draw
one integer in 0..1 for the common sign of Recode, Anchor and
Consensus. Reuse the layout across both changed laws. Use a
fresh layout and goals per group. Reserve 825700..825707
for recipients and 825800..825807 for late change. Only
two structural laws. Eight paired groups per comparison.
No confirmation on these draws.

Fresh test scripts are longer and have bursts of repetitions.
Use default_rng(g+1000000) to draw a 256 by 56 array of
uniform integer keys, then a uniform real matrix of this
shape and then lags 1..6. For floats below .30 with
available lag, copy that earlier key in the same script,
left to right. Report fraction of correct membership
decisions over 14,336 ticks, exact scripts and accuracy
on the final fourteen. Operational target .95. One fewer
mistaken group break in 16 is the useful .0625 gain over
no growth. Keep [harm, sham and interval conventions](../conduit/plan.md).

Compile to one D01 integer program. Encode attributes of
individual keys, generic bit operations and delayed writes.
No table of pairwise labels or answers to scripts. Fit only
the output sign from zero at both deadlines, direct on ties.
Freeze every graph byte at 16 and include separate fresh
induction at 32. Allow five single-thread CPU seconds and
512 MiB per buyer and separately per fit including the
head. Count failed deadlines at zero.

## Feasibility before practice

Test the lag collision, calibrated reference, ordinary random
and structured comparisons, bias toward treating all reports
as pair evidence, and a strong independent conventional attempt.
Include equal-work starts, random generation, a frozen library,
both lag hypotheses, matched-order acquisition replays and
a separately graded privileged reference. Seek exact solvers
and evidence of unresolved placement before scaling. Report
both successes and contradictory observations. A conventional
ceiling retires this source for superiority.

If a material search gap remains, learn proposals for coherent
subsets of bindings from the consequences of paid comparisons.
Train on smaller families and hold out the two complete rules.
Test whether proposals are absent, lost or poorly chosen.
Use the same buyers, solver panel, prices and holdouts through
at most two substantive revisions. A fitted attribute table
with a supplied update can establish a narrower inference
result only. Discovery of the update requires a learned
executable dependency and the full structural tests.
