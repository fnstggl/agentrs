# Predicting the next response on a ring of indicators

D09 development only. The [alignment test](../align/plan.md)
uses a noisy observation of a deterministic trajectory.
One can discard entire sets of bindings because the noise
has limited range. Here a random outcome itself enters the
next state. Every bit sequence has positive probability.
What should an executable predictor remember when the location
of an earlier event is still uncertain? Can experience teach
the learner which delayed connections are worth installing
together and when to leave an uncertain input disconnected?

## Local system

A simulated display has ten indicators with anonymous addresses
0..9 arranged in one ring. A poll gives the address and a
test polarity d = −1 or +1. Encode it as 2 times address plus
one for positive polarity. Every poll samples a new response
y = −1 or +1, which remains visible at the addressed indicator
until that indicator is polled again. The public log contains
all responses, including earlier responses in the same order
when predicting the next outcome. A new order clears them all.

Write z for a value in −1, 0, +1 before the poll. With common
orientation h in −1,+1, the probability of a positive response
is 1/2 + h d z / 4. Use independent uniforms and a strict
less-than comparison. Never expose true probabilities, ring
order, hidden orientation, random numbers or case names.

* Keep uses z = 1 and h = +1. Flip uses z = 1 and h = −1.
* Stripe uses z = −1 for one unknown address and +1 for the
  others. Its sign is random. All three controls ignore history.
* Recent takes z from the more recently polled of the two
  adjacent indicators, zero if neither has been seen yet.
* Agreement uses +1 when both adjacent indicators have been
  polled and show the same value, −1 when both have been polled
  and differ, and zero otherwise.

Inputs for one order are twelve polls fixed in advance. The replies
arrive as one vector after the whole order. Every word is legal
after two compulsory orders of twelve copies of 1 then 3.
This makes the openings identical across structural twins.
The two laws require opposite forecasts, for example with positive
orientation and polarity when two neighbors gave −1 then +1.
A single earlier neighbor is enough to change Recent. A second
one is necessary under Agreement. One may select future polls
using all completed orders, never the replies within an order.

Charge one reset, twelve poll tokens and one read per order.
Record the 24 poll fields and 12 observations separately.
Each ordinary deployment may use 16 or 32 orders (224 or 448
moves). Limit buyers and each fit including calibration separately
to 5 single-thread CPU seconds and 512 MiB. Any failure scores
zero. Rescoring a paid trajectory buys no new response.

## Stream and evaluation

At deployment pass one poll token, emit the forecast, then pass
token 20 for a negative observation or 21 for a positive one.
The next forecast can depend on it. Only poll outputs are scored.
Use D01 delayed stores. The head sees only one of −1, 0, +1
from the deployed graph, including its polarity calculation.
Fit a single sign by signed agreement with the observed bits
(positive on ties), once from scratch at 16 and once at 32
with every graph byte held fixed. Also rebuild the whole graph
from scratch at 32 with access to the full prefix. No graph may
see the response to the poll being predicted.

The target is fresh conditional probability given the actual
previous public observations. Quality is one minus four times
the mean squared difference of predicted and true probabilities,
equivalently one minus mean squared error of the two signed
directions divided by four. Replacing an exactly wrong extreme
forecast with the correct extreme once per 32 polls gives a
.03125 useful gain over no growth. Score all ticks, also record
exact direction matches and final six ticks. Target .95.
Use [paired bounds and harm limits](../conduit/plan.md).
This is a probability forecast. Report any floor by the
appropriate squared error with the full allowed head.

NumPy default_rng(g) for g = 946500..946507 draws a permutation
of ten in ring order, then integers(10) for Stripe and
1−2*integers(2) for the shared sign of the final three laws.
No redraws. Use default_rng(g+100000).random((32,12)) for
purchased outcome thresholds across all buyers and cases.
For fresh goals draw integers(20,size=(256,24)) and then
random((256,24)) from default_rng(g+200000) in that order.
Every program on an installation gets the same generated
public trajectories. Its own forecasts never feed the host.
Reserve g+1000 for recipients, g+2000 for late evidence. No
claim across sources. Two structural mechanisms and eight
independent installation groups.

## Feasibility and learning

Test public witnesses and exact reference execution. Compare
blind and adaptive schedules. Enumerate all 9!/2 distinct rings
and both structural updates, both signs and the controls where
feasible. Give exact pooled solvers their full prior. Examine
marginal belief about individual connections in addition to
the best complete layout. Test abstaining with a neutral forecast
and a strong posterior-based conventional implementation.
Compare equal-work restarts, a fixed library, random programs
and the unchanged readout. Do not call a real tie a replay.
Retire for superiority on a measured conventional ceiling.

If there is headroom, learn the consequence of installing a
delayed connection or leaving it inactive from predictions made
before paid feedback. Train only on smaller rings and simpler
interactions. Investigate how to construct a joint set of writes
from the surviving alternatives. Use the same diagnostic cases,
prices and rivals for at most two substantive revisions. Credit
the designer for all supplied operations, priors and controllers.
A switch between supplied laws or a fitted ring alone cannot
establish invention.
