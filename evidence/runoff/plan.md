# Learning the path of an overflow from noisy total readings

D09 development. The [print screen](../coating/decision.md) had an
exact inverse. Here repeated measurements genuinely vary. The goal
is to predict expected runoff from a longer sequence of water inputs
on a simulated test bed. The target is the conditional mean determined
by the site and inputs, never a new draw of the meter error. A poor
fit to irreducible noise cannot establish headroom. All structures,
measurements and goals are synthetic. No physical control or forecast.

## Process and measurements

Eight empty trays numbered 0..7. Each tick sets one inlet i, volume
v in 0..8 and a drying bit d. Encode by 2(9i+v)+d. First subtract d
from each tray's previous contents, floored at zero. Add the given
volume at the selected site. Retain up to each integer capacity.
Overflow out of a sink reaches a common collector. For a source,
send its overflow to its paired sink. The receiving tray sees its
local input and the delivered volume together, after drying and
before applying its own capacity.

* Keep and Flip. Untreated runoff. Every input goes directly to the
  collector, with opposite meter orientation.
* Local. No links. All capacities four, each site its own sink.
* Direct. A uniformly random partition into four ordered pairs.
  The first site of each pair feeds the second within the same tick.
* Transit. Same wiring, but deliver the source overflow at the next
  tick. Water in transit does not dry. At the end, only delivered and
  collected water counts.

In both structural cases sample each capacity independently and
uniformly from 2..6. A whole case has one gain g uniform on [0.85,1.15]
and a fixed sign s. For Local and both changes use a common random
fair sign. Each purchase resets, submits 1..6 ticks and observes
one signed real number s g M + ε, where M is total collected and
ε is independent zero-mean Gaussian with standard deviation 1.25.
Record resets, tokens, three settings per tick, replies and price.
Each purchase costs one reading and its full actuation. The
opening purchases put two units once into inlet zero, then once
into inlet one on a separate reset, with no drying. The paired
changes share these readings exactly. A repeat costs again and has
fresh noise. Use no rounding. All sequences in the public bounds
are allowed, including repeated volumes, zero input and long gaps.

## Inference and score

Initial D01 program adds the supplied volumes. Freeze one terminal
integer-count program at 16. The only refittable coefficient is a
real signed slope through zero, least squares on the paid prefix,
clamped to [−1.15,1.15]. Use positive one if the fit is unidentified.
At 32 separately refit on identical bytes and test a full fresh build.
No intercept, switching, state or unobserved inputs in the head.
Every method can use the complete published prior including the noise
law, gain range, temporal convention and number of links. Supply the
handwritten per-edge solver as competition and the recovered true
features only as a privileged diagnostic. No experimental seed, goal
sample, simulator state or topology labels given to inference.

For each case use 128 disjoint longer histories of 9..14 ticks.
Draw inlet and drying independently uniform at every tick and volume
uniform in 0..8. For the second half, instead reuse the previous
inlet with probability 1/2 at each step after the first, independently
of all else. Record exact repeats if any. Primary quality is the
fraction of estimated means within 2 units. Two units is the smallest
tray capacity. A larger error can miss one tray's worth of runoff.
Report absolute error as well. A practically useful change over
mass counting must cover four more such decisions in 128. Use 90%
as the diagnostic target, censor higher costs at 32. Judge
predictions against the noise-free mean in a separate call.
No true mean or evaluator labels enter practice.

## Split and first decision

Reserve eight paired screening groups 82100..82107. From Python
Random(key) shuffle the eight indices, pair neighbors in that order,
draw capacities in site order then g then s, choosing from (−1,1).
Each case and buyer restarts Random(120000+key) and uses gauss(0,1.25)
once per paid line, paired by purchase number. For the goals use
Random(320000+key), draw length, then at each tick test repetition
by random()<.5 when applicable, otherwise draw the inlet, then v
and d. Keep a fixed public tape independent of all host keys for
paired buyers, hypothesis search and tie breaking. These are
development data only. No claim from the eight groups or on precision
using the number of individual goals. Apply simultaneous two-sided
95% bounds to all reported primary paired contrasts over whole groups.

First verify count collisions, informative tests, a stop and a joint
control, expressivity including actual delayed writes, noise limits,
exact small support, calibrated headroom and competing induction.
Measure gain using known features on the same noisy readings. Give
fresh optimized full search at both budgets, blind and adaptive
buyers, analytical competitors, matched random selection and a
frozen library access to all probes and the same prior. Check the
possibility of exact reconstruction under the common work limit.
Retire on an accessible ceiling in either required law. Include
external challenges. Make a learned edit immediately if unsettled.

A structural test would withhold entire combinations of connections
and timing, use empty starts or disjoint practice on unconnected and
partially connected trays, and test the complete linked changes here
on fresh draws after registering the procedure. Picking a provided
diagram or fitting capacities cannot count as invention. Keep the
compiler and other supplied knowledge visible. The two new questions
are whether experience can teach which connections should survive
despite noisy data, and whether their executable use preserves the
benefit of further measurements through a fresh fit.
