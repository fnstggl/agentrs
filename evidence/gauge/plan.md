# Inferring a monitor from noisy indicator readings

D09 development only. On the [surface study](../survey/decision.md)
the only fit available after freezing learned the complete display
convention from the first reading. Also, most uncertainty concerned
static locations. Here the representation must update an estimate
of the current condition after every event. A later fresh readout
can learn two actual calibration parameters from noisy data. The
task models forecasting what fraction of monitors will show an alarm
when replaying a sequence of diagnostic reports. It is a local
simulation. There is no connection to equipment or external data.

## Information and price

A reset costs one action. Submit eight tokens and request the eight
binary readings together at a cost of ten actions in total. Report
the 24 individual field settings and eight responses separately.
The sign bit of a report indicates which of two possibilities the
instrument supports. The second bit distinguishes two report formats.
A token is 4j+2f+s, with connector j from 0 through 8 and bits f,s.
The first two purchases are [32] eight times, then [33] eight times.
Thereafter any eight tokens are legal, repetitions included. Use
one shared stream of independent uniforms per paired group, indexed
by purchase then position. No mid-purchase feedback, state, probabilities,
calibration, installation key or mechanism reaches the investigator.
Each new order samples fresh readings, including repeated orders.
Commit the word and any forecast before access to its reply.

## Mechanisms

A binary condition persists with probability (5+r)/10 per tick.
A current report has signed reliability e/5. A second format can
carry information about whether the condition persisted. For a
hidden binary variable X in {-1,1}, an observation favoring its
positive value has likelihood proportional to 1+eX/5. In a
change report X is the product of the previous and current conditions.
The monitor propagates the posterior mean, quantized to an integer
z from -32 through 32. Reset z to zero. Round nearest after each
tick with halves away from zero. Use exact rational arithmetic.
With e equal to (2s−1) times the connector gain the rules are

* Memoryless gives 32e/5.
* Current evidence gives 32(5rz+160e)/(800+rez).
* Change evidence gives 5z(r+e)/(25+re).

These last two follow by conditioning the two-state transition.
Each device uses a single rule for each format. Keep and Invert
use the memoryless rule and gains all +4. Rewire uses the same
rule with new signed gains. Filter uses current evidence in both
formats. Flux uses current evidence on format zero and change
evidence on format one. A new state is needed for Filter. Flux
requires an interaction between present evidence and the preceding
belief. For these two, calibration orders coincide exactly.
A format-one measurement from rest is uninformative on Flux, but
can reverse or amplify a prior estimate after a current measurement.
Keep all cases even if the acquired record fails to identify a
distinction. A finite noisy transcript cannot certify truth.

After the update the chance of displaying one is a+bz/32.
Use NumPy default_rng(g) for g in 478100 through 478107. Choose
eight gains independently by integers(4,size=8) indexing
[-4,-2,2,4], append the reference gain +4 at 8. Then draw
r from [3,4] by integers(2), a from [.4,.5,.6] by integers(3)
and the slope .34 times 1−2*integers(2). Use a for all five.
Keep has positive slope, Invert negative. Others share the drawn
slope. Use default_rng(g+100000).random((32,8)) and compare
strictly below probability. Hold back g+20000 for recipients.
Use no other prior information about individual draws. Reserve
separate studies and use no promotion or sealed evaluation draws.

## Generalization and readout

On each group use default_rng(g+200000).integers(36,size=(128,24))
as unseen goals. Test all 24 outputs of all longer words. The
primary [0,1] measure is one minus mean absolute error relative
to the true display probability. This equals agreement with the
correct decision averaged over a uniform alarm threshold on [0,1].
Keep exact equality and mean squared error separately. Service .95,
minimum useful advantage over no growth .04, or about one threshold
decision in 24, harm .02. Require simultaneous two-sided 95%
Hoeffding bounds over eight paired histories with 50,000 descriptive
contrasts. Report group effects even if the intervals are vacuous.
No positive inference from this screen.

The starting representation uses the current signed connector only.
The head receives **only** the scalar output of a single D01 program,
with no time, connector or other state. Refit from scratch by
averaging the six (a,b) pairs with weights proportional to their
likelihood on all observed Bernoulli outcomes, equal prior. Thus a
single affine calibration applies to all queries. Use the identical
fit for the privileged true graph. Separately test true coefficients
as an evaluator ceiling. Discard hidden state and search records at
release. Freeze at 16 with fresh readouts at 16 and 32 plus an
eligible fresh reconstruction at 32 for each solver. D01 limit 32
cells, 256 nodes, 65,536 units including all tables. Integer arithmetic
and bounded quantization tables are allowed. No table of answers to
words or direct invocation of the simulator. Every solver gets the
same generative law, head, evidence, allowable operations and prior.

## Pilot before fitting a learner

Allow five CPU seconds per fit including export, ten per investigation
for 32 purchases, one thread and 512 MiB peak per process. Zero
quality on a missed cap. Record grading work separately. Compare
blind uniform, balanced coverage and a feedback buyer. Retain the
strongest conventional pooled solver, all feasible exact enumeration,
a no-growth memoryless bank, untrained random, and the privileged
graph. Search can use the public population law, including its
calibration and exact transition formulas. Test conditional ambiguity
and legal separation before any training. A constant can justifiably
stop on a known unchanged setup with known calibration. Distinguish
that control from purchased installation evidence.

The first question is whether even the best supplied conventional
model has room to improve through a revised executable update.
Check the privileged fit and a strong posterior estimator against
the same observations. If the remaining error is calibration noise
alone, test that explanation before deciding whether to train. If
there is a useful, learnable deficit, generate an update from paid
data on different processes. Do not credit a choice within the
supplied bank as invention. Keep received events, provisional
representations, practice, binding, inquiry, calibration and grades
separate. Retire after at most two substantive revisions.
