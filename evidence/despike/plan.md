# Which earlier samples remove a spike?

D09 development. The [cursor experiment](../snap/decision.md)
trained a measure of utility on arbitrary paths. Its selector
often threw away memory that ordinary fitting could preserve.
Here the intended test is learning from paired changes with a
common final input. Which delays belong together in a new
executable subexpression? Can the recipient test the grouping
before accepting it? Check conventional solvers first.

The application is replacing a stream filter used to suppress
transient glitches. Nested order statistics can pass a sample
or remove it depending on the other values grouped with it.
The addresses are relative ages in a rolling window. There is
one response stream and no observation of any intermediate
group or past input's effect. Local simulation only.

## Orders and goals

One order resets to zero, supplies 35 samples in 0..7 and
requests a single batch of four output levels on the last
four ticks. This costs 37 primitive moves including reset
and request. Age zero is current. Age 31 is the oldest.
All sequences are legal after two constant orders, zeros
and then sevens. Purchase 32 orders. A buyer sees only this
interface, prices and distribution, its own commands, replies
and randomness. No task or generator identifiers, hidden
delays, order statistics, corruption indicators or goals.
Report every order, pre-reply forecast and bill.

Use numpy.random.default_rng(g) for g=1218100..1218107.
Draw an integer lag in 1..31 then a reversal bit by integers(2),
then permutation(32)[:15]. Reuse the draws across five rules.

* Keep returns the latest value.
* Reverse returns seven minus that value.
* Lag returns the value at the single drawn lag.
* Wide groups the 15 ages consecutively into three sets of
  five. Return the median of the three within-set medians.
* Deep groups the same ages into five sets of three. Return
  the median of the five within-set medians.

Apply reversal (seven minus value) if drawn to the last three
rules only. At every measured tick add an independent offset
modulo eight after coding. With default_rng([91021,g]) draw
random((32,4)) < .05 then integers(1,8,size=(32,4)). Multiply
these two arrays. This disturbance never feeds back. Even a
constant probe is paid in full. Wrong-lag, recoding, no edit
and both structural changes contribute separately.

Use default_rng([91022,g]) to generate 64 fresh independent
streams by integers(8,size=(64,63)). Next generate 64 stepped
streams. Draw an independent array of the same size, then a
random((64,63)) array. At each index after the first, keep
the preceding emitted value if the random entry is below .65,
otherwise take the new integer. Grade clean exact output at
indices 31 through 62 on both streams, 4,096 scored ticks
per installation. Report both strata. Quality goal .90.
Set the useful margin over no growth at 1/32, one fewer
wrong sample per evaluated suffix. Harm limit .02, including
misleading transfer. Pair by eight whole groups and allocate
two-sided simultaneous 95% bounded intervals over at most
50,000 development comparisons. No promotion at that power.

## Software and controls

Release one D01 graph computing a level. Initialize all registers
to zero. No target-specific opcode or history-answer table.
The readout can only reverse or keep the output, fitted to
minimize paid exact errors with ties retaining the level. Fit
fresh at 16 and refit from zero on all 32 without changing
anything in the frozen program. Also rebuild on all 32.
Five CPU seconds each for buying and each fitted release,
512 MiB RSS and one numerical thread. Score zero for a miss.
Report diagnostic excess-work fits separately.

For conventional competition a proposal is a list of disjoint
nonempty groups of unique ages 0..31. Canonicalize by sorting
ages inside groups and groups lexicographically. Use one,
three or five groups of width one, three or five, at most
15 leaves total. Return the median of group medians. Include
every allowed single lag and let every competitor use the
actual distribution. The structural learner can build further
circuits within the VM contract. A supplied topology gets
engineering credit. Competitive entry points buyer(ask) return
a dictionary with lists x,y,events, one entry per order.
Call ask(word) with a Python list of 35 ints for a list of four
ints. Commit forecasts to events before asking. solve(x,y)
returns (spec,work) for the ordered public prefix of 16 or 32
lists, JSON-compatible work including proposal and effort counts.

Screen independent uniform, spread and paired interventions,
adaptive disagreement, conventional pooled induction, alternate
restarts, a strong fixed library, random construction and an
independent competitor. Include a small exact reference and
test whether a solver already reaches ceiling. Preserve costs,
replay and controls on failure. If useful headroom survives,
test learning with smaller filters on separately drawn practice
sessions, withholding both 15-input compositions. Limit this
source to two substantive revisions. Reserve g+1000 for reuse
and g+2000 for a late challenge. Keep all these cases out of
training, validation and any confirmation.
