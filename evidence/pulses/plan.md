# Which earlier pulse affects the next reading?

D09 development screen. A balanced price in the [allocation study](../allot/review/ep_replay.md)
exposed a blind spot of learning one multiplier per scalar update.
Test whether a shared learner can construct useful hidden state by
preserving **pair information**. The application is predicting cumulative
squared changes reported by an uncalibrated two-track instrument during
long test sequences. This is a local numerical simulator. No physical
instrument, real control process or external dataset is involved.

## Information available

A trace starts from rest and contains zero to ten pulses, followed by
a request for the terminal reading. Each integer in 0..63 gives the
channel in its low four bits, a polarity reversal in bit four and
track 0 or 1 in bit five. Call the signed channel displacement x.
Reset, each pulse and the final request each cost one action.
One scalar response, with repetition paid in full. Observe first
the empty trace and then [0]. Use 32 traces, with real prefix
scores at 16. Hide channel weights, mechanism, key, random state,
noise, intermediate displacements and all goal traces from inference.

For each of eight paired development groups 263100 through 263107 use
Python Random(g). In channel order draw sixteen inclusive integers
in 8..32, multiplying each by 1−2*getrandbits(1) immediately after
drawing its magnitude. Then draw a rotation uniformly in 1..15,
an offset in [30,50], a scale in [.9,1.1] and a display sign by the
same bit rule. Multiply channel weights by −1 for a reversed pulse.

* **Plain** counts the sum of x². Use channel weights 8 at indices 0..7
  and 24 elsewhere. **Invert** changes only the display sign. Use
  positive display for Plain, negative for Invert.
* **Rotate** changes the channel of the plain operation by looking up
  (index + rotation) modulo 16. No temporal dependence.
* **Follow** sums (x−z)² with z the latest displacement on the same
  track before the current pulse, initially zero.
* **Bridge** uses the last displacement on the other track. Writing to
  one track can now affect any number of later pulses on the other.

The latter two use the same sixteen unknown displacements. All laws
share the same offset and scale. Rotate and both changes use the drawn
sign. Divide the sum by 1024, multiply by scale, add offset and apply
display sign. Return this value plus Gaussian noise of standard
deviation .14 from Random(g+200000), gauss in call order. Measurement
and goal noise are separate. Score against clean outputs.

A global reversal of the hidden displacement vector preserves **every**
observation for either changed law. With the stated symmetric prior this
persists conditionally on every adaptive history by induction. The mean
of every signed component remains zero. Relative signs and temporal
edges still matter. A buyer can reveal a product by reversing just one
of two pulses. A reference polarity chosen internally is legitimate.
Keep a conventional solver that fixes one orientation and exploits it.

## Holdout and cost

Use Random(g+900000) for 128 independent goal sequences, length
drawn uniformly from 12..16 inclusive, then uniform pulse codes in
order. Hold all scored drawings fixed through the screening process.
Success means absolute error at most .75, below one nominal squared
full-scale pulse. Report hit fraction, mean absolute error, first cap
reaching 104/128, capped traces at 32 and censoring. The minimum
worthwhile improvement is four independent job decisions per 128 above
no growth. Dollar costs are zero. The eight groups are the sampling
units. Retain all five laws, failures and ties. Development only.

Freeze one D01 integer computation after the first 16 observations,
including its scalar tables, selectors, constants, delayed writes and
input mapping. At most eight registers and 128 nodes within existing
table limits. Arithmetic and individual channel tables are allowed.
No answer tables or pair tables. Read one integer in 0..65536 from
the terminal step. The only fitted output uses the integer divided by
1024. Fit an affine line from zero by squared error with a unit penalty
on squared distance of its slope from the sign of the empty reading.
Use each arm's same bytes for fresh fits at 16 and 32. Also allow a new
fit at 32 from all purchases and the full inference budget. Allocate
15 CPU seconds and 4 GiB per buyer and separately per solver suite at
each cap, one thread. Charge all proposals regardless of final selection.
Overruns get zero hits. Separate grading, training, transfer, reusable
setup and verification costs. Keep a one-call stopping diagnostic.

## Feasibility before training

Show earlier-state collisions, experimental separation, exact deployment
within the typed limits, noisy true-structure fit and reversed sentinel.
Test passive, designed coverage, active interference measurements and
strong pooled inversion. Preserve the original stateless law, entire
rotation library, random generation, linear second-moment estimation,
alternative schedules of nonlinear reconstruction, conventional
identification and any stronger challenge. Keep the strongest available
solver even on identical numerical predictions. If a legitimate solver
already saturates either changed law at either cap, retire this development
source for superiority.

Contingent on headroom, test learned synthesis of conditional reads
and writes and a learned rule for accumulating second moments. Practice
may buy measurements only on smaller installations with one effective
delay cell or no memory. Neither two-cell composition is available
in practice. Keep fresh recipient installations with changed channel
names, rates and displays separate. Do not use any independent source
reserved for transfer. A negative second revision retires this source.
