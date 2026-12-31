# Which records update the same predictor?

D09 development. The [pulse experiment](../pulses/plan.md) tests
sign-invariant relations. A single reference channel and individual
power probes resolved every held order at 32 in the active pilot.
Here identities are arbitrary under a whole permutation group. An
experiment involving just one reference can identify a neighborhood,
while leaving all relationships outside it undetermined. Test whether
learning to represent **common history** can guide both experiments and
reconstruction in a variable-length stream encoder.

The application is planning space for interleaved sensor records,
using only the aggregate cost of writing a block. The source is a
local arithmetic simulator. Nothing is sent to a real encoder,
instrument, network or service. Use a clean public port, separate
deployment evaluator and one actual D01 program per fit.

## Data and intervention

Each block resets the encoder. Submit zero to ten tokens and request
the terminal price. A token is 16 times a channel in 0..35 plus an
integer value in 0..15. Charge one reset, one action per submitted
record and one terminal request. Count both field settings as well.
Test 32 blocks, starting with the empty block and then [15]. Choices
can be arbitrary and can repeat. Histories, choices and past prices
are public. Withhold intermediate forecasts, bit costs, context
addresses, mechanism, generator key, noise and future goals.

For residual r between −30 and 30 assign the signed integer index
2r for r ≥ 0 and −2r−1 for r < 0. Use the bit length of the Elias
gamma code of the index plus one. Sum the lengths over the block.
The context is updated after computing the residual for a record.

* **Raw** always predicts zero. **Reverse** changes only the display
  sign. **Level** predicts a shared constant in 1..15.
* **Delta** predicts the last value written in the same context.
* **Trend** predicts twice the last value minus the one before that,
  requiring a second delayed value for each context.

Missing prior values are zero. For each paired group 355200..355207
use Python Random(g) to shuffle a list of six copies each of
0,1,2,3,4,5 in sorted order. Channel j updates the context at
position j of that list in both changed mechanisms. Draw the Level
constant uniformly in 1..15, an overhead in [24,40], a per-bit cost
in [.9,1.1] and a display sign by 1−2*getrandbits(1). Raw shows
positive, Reverse negative, all others use the draw. Return the signed
sum of overhead and bit cost plus independent Gaussian noise of
standard deviation .12 from Random(g+100000), gauss in order. Share
noise across the cases of a group. Keep untouched cases of every kind.

## What generalizes

For the population prior, conditional on any paid evidence,
the named context of a fixed channel remains uniform on 0..5.
Simultaneously renaming the six contexts preserves every forecast,
including under feedback-dependent experiments. A representation of
whether two events have a common predecessor can still be informative.
For a concrete collision, alternate two different channels carrying
the same value, then compare with one repeated channel. The initial
computation sees only the values. Also find an experiment on which a
first-order predictor and a second-order predictor require opposite
repairs. Keep explicit ambiguity under limited testing distinct
from a limitation of the executor.

Evaluate all groups using 128 new blocks from Random(g+800000).
Draw each length uniformly in 18..24, then draw that many uniform
integers in 0..575. Hold out all these longer histories. For any
subsequent experience use small catalogs with up to three contexts
and at most one independently learned predictor state per context
or ungrouped two-step signals. Reserve all six-context compositions
and novel recipient installations for application. State and grouping
outputs are never training targets. Only paid terminal prices are.
Whole new installations change prices, coding and channel indices.
Two independent outside sources remain reserved.

## Deployment and decision

The initial representation is a stateless sum of signed residual
code lengths using a prediction of zero. Allow up to 20 registers
and 192 nodes subject to the existing D01 limits. Send the raw token
and one terminal symbol 576. A program may contain lookup tables
for arithmetic, one token's fields and the hypothesized grouping.
No table of answers or pair labels. Read one nonnegative bit count
up to 264. The only allowed head fits the price by an affine function
of that number with a free intercept and unit penalty on squared
distance of slope from the sign of the empty reading. Fit from
scratch on 16 and 32 using identical graph bytes frozen at 16.
Also include unrestricted same-cap rebuilding from all 32 readings.

Score one hit for absolute error at most .8 price units against the
clean target. This separates even the smallest two-bit change at
the allowed rates. Also give mean absolute error, first tested cap
with 104/128 hits, failures and censoring above 32. A useful gain
requires four additional correct block quotes per 128 over no growth.
One thread. At most 15 CPU seconds per buyer and a separate 15 per
solver at each cap, 4 GiB peak, overruns counted as failures.
Include proposals, failed searches, compilation and retained bytes.
Measure validation and cold execution separately. Use paired contrasts
by whole group and simultaneous two-sided 95% bounds as in the
[pulse screen](../pulses/screen.md). No confirmation from these draws.

Before learning, test exact expressibility, observation collisions,
noisy true readout and wrong sign, a direct library, passive coverage,
deliberate and feedback-based acquisition, conventional inference and
an independent challenge. Include all genuine competitors even on
identical forecasts. A conventional ceiling in either changed class
at 16 or 32 retires this test. Otherwise immediately test the learned
structural procedure and isolate the limiting mechanism. Permit at
most two substantive revisions before retiring this application.
