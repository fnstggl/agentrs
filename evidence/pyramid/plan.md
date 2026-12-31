# Reconstructing a hierarchy from rounding errors

D09 development. The [reservation experiment](../reserve/decision.md)
left even a judge with the best of eleven banks short of the required
accuracy in Reserve. Replacing the selector could never have closed that
gap on its own. Test whether a learner can **construct a missing relation
by composing smaller, experimentally measured distinctions**. Change
both the proposed representation and the means of getting evidence. Use
a case where short controlled experiments on components are possible.
Test the strongest conventional reconstruction first.

## What is measured

A simulated meter receives 27 simultaneous three-bit nonnegative readings.
It reports one integer per frame. The purpose is reproducing an integer
aggregation circuit for longer recordings when only the total can be read.
No noise, external hardware, names, examples from users or supplied
solutions. This is a symmetry problem. The channels are exchangeable,
locations on the input wire imply no spatial relationship. The original
instrument takes the floor of the sum divided by 27 each frame.

The replacements wire the channels to a balanced ternary tree. Every
internal unit adds the three inputs and its own remainder, emits the
integer quotient on division by three and may store the remainder for
the next frame. New values flow to parents in that same frame. Reset
clears all remainders. Tree shape, arithmetic, allowed measurements and
general controls are public. No observed partial totals, dividers,
installation identifiers, permutations, display signs or random states.

* Flat keeps the original. Flip reverses the display to 7 minus the value.
* Tap replaces the first entry of the flat sum by a second copy of a
  different channel, keeping the denominator.
* Drop discards the remainder at every node.
* Carry retains the remainder at every node. A history can now affect
  the next answer through several different paths.

For groups g from 412900 through 412907, use Python Random(g). Shuffle
list(range(27)) in place, draw randrange(1,27), then getrandbits(1).
Read the shuffled list in threes, then group the result in threes and
repeat. Share the tree for Drop and Carry. Use the second draw for Tap.
Use the last draw as a common fair flip for Tap, Drop and Carry. Reserve
g+1000 for later within-family reuse with new public names, opposite
display and a different rounding policy. Practice, if warranted, will
exclude the joint three-level mechanism and the reserved draws.

## Port and score

A purchase supplies four frames after reset. Return all four readings
together. A frame is nine successive tokens, each storing three values
in wire order, least significant first, in base eight. Add 512 times
the zero-based token position within the frame. Charge one reset,
36 submitted tokens and one final request, 38 actions total. Track all
108 field settings and four replies separately. All four frames are
committed before a reply. First buy an all-zero purchase and one with
successive spatial constants 1, 2, 3, 4. Then any 14 legal purchases.
Freeze through 16 and buy 16 further legal purchases. Repeats cost the
same. No interventions can address an internal component. At 16 and 32
recalibrate the identical D01 program from scratch. A separate cold fit
uses all 32 with equal resources. The only head chooses identity or
7 minus the graph output by most exact hits on bought rows, identity
on ties. No input, history or calibration counter reaches it. Use the
D01 limits of 256 instructions, 32 cells and 65,536 charged units.
Answer after the ninth token of every frame.

Generate 128 new recordings of twelve frames per group with
Random(g+200000). For the first 64 draw all entries by randrange(8)
in recording, frame and wire order. For each of the other 64 draw the
first frame independently the same way. Each later frame updates
each wire by adding choice([-1,0,1]) with clipping into 0..7.
Primary quality is fraction of the 1,536 exact frame predictions.
Report both regimes, first and later frame accuracy, paid error,
structural matches and inverted sentinel. Two points over Flat is a
minimum practical effect, approximately one additional correct reading
per four recordings. Use .95 for the service target. No timing claim.

Single CPU thread, 10 CPU seconds total for buying and five seconds
for a fit including export. 512 MiB high-water limit. Score violations
zero. Preserve the excess-work frontier separately. Report setup,
simulation, discovery, repeated measurements, prediction and verification
separately. Eight groups are dependent across buyers and laws. Use a
two-sided 95% simultaneous Hoeffding band for at most 100,000 development
comparisons with group-level pairing. Report rare harm power separately.
No control may be excluded by score. No gate claim on this development
panel. No later stage, claim of independent approval or sealed data.

## Veto before training

Compare independent, fixed directed and adaptive acquisition. Retain
the strongest available conventional tree reconstruction with freedom to
reorder, invert cumulative sums, pool and refit. Include comparisons to
flat, left-to-right grouping, direct specialization, perfect-structure
fitter and a wrong program. Verify that two underlying laws agree on
the openings and that their difference is observable. Measure the
minimum error of any deterministic head on the start. Check what can
be identified under a long legal set of measurements and what can only
be inferred at 16 and 32. Give a separate reader the chance to solve
the problem before practice. Keep simple shortcut solutions.

A single ceiling on a required class with the primary information
blocks that superiority comparison. A solver that reaches the ceiling
under its own buyer is a sentinel and a reason to retire for superiority.
Do not search for a favorable subset of schedules. If still informative,
investigate self-supervised composition of new connections from responses
at smaller scales. Use the strongest solver throughout. Keep the reference
algebra separate from learning. At most two substantive revisions to
the same diagnostic. Record every failed screen.
