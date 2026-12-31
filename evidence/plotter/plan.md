# Inferring a trail from overlap warnings

D09 development only. In the [priority editor](../precedence/decision.md),
pair evidence left many assignments open. A program that avoided
inferences was often safer than composing them. Can the learner
propose a *joint* assignment from a set of observed returns?
Here exact consistency can be checked on the public reports.
No external application, personal data or real device is involved.

The use case is importing movement macros into a repeating tile
editor. Preview must predict which strokes will hit a marked
pixel. Unlike the earlier [survey](../survey/plan.md), the
positions are unknown, the surface starts blank and each step
changes the image. Unlike the [stamp meter](../coating/plan.md),
there is one moving point and every landing is observed.
Several movements can compose to a loop even when none reverses
another. A mistaken displacement shifts subsequent positions
until the next coincidence. Learn to assign movements as a
group, if the conventional calibration leaves room to do so.

## Public interface and scoring

One order resets the cursor to a marked origin on a seven by
seven repeating tile. Other cells are blank. Macro keys 0..47
are a bijection onto the 48 nonzero row and column displacements.
Apply displacement modulo seven on each axis. Return one bit
per step indicating whether its destination was marked **before**
the operation. The changed tools then update only the destination.

* Paint marks it permanently until the reset.
* Toggle reverses its mark on every landing.

The old Keep and Flip controls test immediate repetition of
the last key. Recode tests equality two steps back. Missing
keys never match. Keep uses the direct bit, Flip its opposite.
The other three use a common unknown global sign. No report
noise. No location, orientation, color state, goal scripts
or command mapping is returned. Each buyer sees only key
choices, past reports and public prices. It may repeat any
key and adapt between orders. The first orders are four
copies of key 0 and four copies of key 1. Both changed laws
always have the same openings. All later orders contain
32 keys. Charge one reset, one per key and one read of
the whole report. At 16 orders this costs 488 moves, at
32 it costs 1,032. There is no inside-order feedback.
Record predicted responses or choice rules before replies.

On development groups g = 806100..806107, use NumPy default_rng(g)
to permute the integers 1..48, decoded as row times seven plus
column. Then draw a sign in 0..1. Couple the five cases per group.
Reserve 806200..806207 for recipients and 806300..806307 for
late changes. No reuse for confirmation. Two changed mechanisms
and eight independent groups. Goals use default_rng(g+1000000)
to draw 256 independent 56-key scripts uniformly, then uniform
floats of the same shape and integer lags 1..7. For a float
below .2 with an available lag, copy the key at that lag,
working from left to right. Grade every landing, 14,336 bits,
and report exact scripts and the last fourteen steps separately.
Use mean correct decisions. The service goal is .95. Require
a useful advantage of .0625 over the old readout, one avoided
bad warning per sixteen strokes. Keep the [prior harm, sham
and uncertainty rules](../conduit/plan.md).

Give each buyer and each solver, separately, five single-thread
CPU seconds and 512 MiB. Include the head in solver time.
A missed cap scores zero. Emit a D01 integer program and
allow only a single output reversal fitted by agreement on
all paid reports, direct on ties. Freeze every graph byte at
16 and fit from zero at both deadlines. Include fresh induction
at 32 and report the privileged true program separately.

## Before practice

The first two contacts of a key followed by its opposite are
0 and 1. With any other second key they are 0 and 0. For
three distinct keys without an inverse pair the third contact
is one exactly when their displacements sum to zero. The
second and third keys alone cannot decide it. Repeating an
inverse pair twice produces 0111 on Paint and 0110 on Toggle.
Fourteen repeats of one key also distinguish them. These
examples concern clean bits before orientation.

Check these statements, layout ambiguities, the old readout's
collision floor, the true program and feasibility of conventional
reconstruction. Compare passive uniform and coverage scripts,
active calibration and independent challenges with the same public
interface. Include the old head, both lags, random, a frozen
library, conventional optimization, cold reconstruction and
identity replay. Do not withhold a known algorithm. Look for an
exact affordable calibration with a proof or an executed upper
bound. If a strong conventional method saturates, keep it and
retire this source. Otherwise test whether experience predicting
which partial movements close a measured loop improves the
generation of whole executable hypotheses. Preserve this
distribution and meter through at most two substantive revisions.
