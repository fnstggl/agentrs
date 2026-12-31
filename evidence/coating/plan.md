# Learning what overlapping impressions leave behind

D09 exploratory screen. An [early font scan](../spacing/decision.md)
could leave whole glyphs untouched. In a repeating print, one
impression exposes the entire pattern to the meter. The observer can
translate it and stamp again. Which spatial dependencies can the
observer learn from the combined ink reading? Can a frozen program
track those dependencies across many more impressions? No physical
or downstream claim. The previous [rank-filter study](../stencil_lab/decision.md)
gave 16 site labels for each image and used a fixed cascade grammar.
Here the only measurement is one total. The task requires an evolving
field of contacts across time and receives no site labels.

## Meter and interface

A tile has 8 rows and 8 columns with periodic boundaries. A stamp
has 17 distinct marked pixels sampled uniformly without replacement.
Token 8r+c applies that same stamp translated down r rows and right c
columns, reducing each coordinate modulo eight. Each request starts
from an empty tile and consists of one through six tokens. Repetitions
and arbitrary translations are legal. Charge a reset, number of
positions, two coordinate settings per token and a terminal reply.
Keep every purchase, even identical repeats. Begin with [0], then
[0,0]. A second deposit at one site still contributes to all modes
except the single-coat case. Preserve paired openings through the
first request. For the two changes below, also check behavior on
identical arbitrary nonoverlapping impressions where feasible.

For a history let d(p) be the number of deposits at pixel p.

* Keep, Flip report total mass 17 times length with opposite signs.
* Offset retains total mass but the dispenser skips any command
  immediately repeating the previous translation, including a chain
  of repeats. This is a cheap state control.
* Single measures the number of sites with any ink.
* Double measures the sum over p of min(2,d(p)). A second coat
  thickens the film. Further deposits there do nothing.

Draw a scale A uniformly from 9..23 and a positive baseline B from
1..12. For quantity m return sign × (B + floor((A m + 4) / 8)).
Offset and the two changes share a fair random sign. For screening
use Python Random with integer seeds 71500..71507, in order sample
17 sites from range(64), draw A then B by randint then sign by
choice((-1,1)). Do not give seeds, shape, mode, scale or offset to
solvers. Aim to recover useful dependencies up to common translation.
Unless a probe separates them, count reflections with the same pair
overlap as unresolved. A shape with identical readings on all legal
purchases but different longer behavior would be an ambiguity
control. An unsuccessful search cannot prove such ambiguity.

## Deployment

One D01 program emits one terminal count. The starting program counts
17 per command. At 16 freeze everything about the program. At 16 and
32 fit a fresh real intercept and slope by minimum-norm least squares
on magnitude versus that count. Predict rounded magnitude, half up
with 1e−9 tie tolerance, clipped below at zero, restoring the prefix
sign. At zero purchases use public midpoint slope 2 and intercept
6.5, positive. No sites, phase, raw events or external storage in the
readout. Check actual resource limits including table lengths. A
human-supplied threshold, shift, bit operation or search strategy has
to be credited. Fitting a supplied stamp template provides no evidence
by itself for learned representation invention.

Evaluate 128 goal lines per tile, length 8..12 inclusive, with one
fresh Random(830000+key). Draw length then first position uniformly
in range(64). For the first 64 lines continue with independent
positions. For the last 64 use a walk, adding independent row and
column steps in −1..1 by randint and wrapping at each position.
Score within one meter division, a tolerance of the order of one
pixel of area. Also report exact hits and absolute error. A useful
gain over mass counting would be four more acceptable decisions per
128 lines. Keep all cases. The diagnostic target is 90% at a tested
cap, censor above 32. Only independent tile draws count as units.
Use simultaneous two-sided 95% bounds on paired differences across
all reported primary comparisons.

## First veto

Before training, check exposure, representability, executable
collisions, a joint measurement, a no-change optimum, exhaustive
small cases, and actual reconstruction quality of strong conventional
solvers at 16 and 32. Compare deliberate pair coverage, blind mixed
lines and an adaptive buyer on the same price schedule. Include a
fresh search on all measurements and frozen refits. Report cost and
differing data rights. Keep independently designed challengers even
if they saturate. Retire for superiority on an ordinary ceiling in a
required class at either budget. Rerun no historical approvals.
Training, if warranted, must reserve complete structural compositions
and new pattern draws, use paid public outcomes only and generate
executable dependencies through a learned path. No confirmation on
this screen and no independent-source or retention claim from it.
