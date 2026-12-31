# How should a queue respond to an unsuccessful request?

D09 development only. With [a ring](../beacons/plan.md), visiting
all addresses once ensured that later polls often saw both
required inputs. A conventional sweep solved every changed
case at the second deadline. Keep the causal interface and
the question of whether to retain evidence from previous
events. Here **which previous events are relevant depends
on intervening outcomes**, and several unknown contributions
are simultaneously active.

The application is a local model of an adaptive job dispatcher.
A client needs a forecast of the probability the next request
will be accepted. The experimental control chooses a job type
and one of two directions of resource adjustment. There are
no external jobs, actual users or pretrained policies. The
[earlier duration study](../departure/plan.md) reported actual
finish times. Here a denial can itself retract earlier work.

## Client and simulator

Use twelve requests per order, issued before seeing the twelve
answers. A new order clears all state. Each request is 2k plus
one for the positive direction or 2k for the negative. Job types
k range from 0 to 13. Denote the direction by d in {−1,+1}.
The first two orders comprise twelve copies of 1 and then
twelve copies of 0. All later words are unrestricted. Pay
one reset, twelve request tokens and one read per order. Count
24 fields and twelve noisy outcomes. At 16 and 32 orders
the cost is 224 and 448 primitive moves. The first answer
is available at move 14. No access to case, gain, sign, noise,
fresh trajectories or true probabilities.

The probability of acceptance is .5 + h d z/20. The hidden
orientation h is +1 or −1. Sample a positive response for
a uniform draw strictly below this probability, −1 otherwise.

* Keep uses z = 5, h = +1. Flip uses z = 5, h = −1.
* Stripe uses z = 5 except on one nonzero type where it
  uses −5. Its orientation varies. These three controls
  require no queue.
* For the two changed rules, a queue stores at most three
  **signed loads**. Missing loads are zero. The demand z
  is twice the newest load plus the next two loads. Evaluate
  before sampling. If accepted, insert d times the gain of
  this type at the front, dropping the oldest if needed.
  Zero loads still occupy space.
* Hold preserves all loads on a denial. Undo removes the
  newest if present, shifting the rest forward and leaving
  an empty position at the end.

Gains at 0 and 1 are 0 and 2. The other twelve are independent
uniform values from −2,−1,1,2. They have 4¹² joint assignments.
There are no deterministic feasibility cuts from the binary
responses. Both changed laws always use z=0 on the two opening
orders. Under positive orientation, two accepted requests of
types 1 with opposite directions (positive then negative) put
loads −2,2 at the front. After a denial, the next positive
request uses z=−2 on Hold and z=4 on Undo. A neutral previous
load and the same current request give a different probability.
All these histories have positive probability. A single order
can expose different distributions but cannot certify a law.

## Paired evidence

Use default_rng(g) for g = 963200..963207. Draw integers(4,size=12)
indexing [−2,−1,1,2], then integers(1,14) for Stripe and
1−2*integers(2) for the orientation of the final three cases.
Couple the purchase uniforms by group, order and tick using
default_rng(g+100000).random((32,12)). Draw the 256 fresh words
of length 24 from default_rng(g+200000) by integers(28,size=(256,24)),
then random((256,24)) for their outcomes. Reserve g+1000 for
recipients and g+2000 for delayed repairs. Only two structural
rules and eight paired installations. No confirmation here.

Every fitted program receives the same actual public outcomes
on an installation, after emitting the corresponding forecast.
An outcome token is 28 for denial, 29 for acceptance. Use one
causal D01 program yielding an integer in −8..8 on a request,
including direction. The sole head parameter is a sign. Fit
by maximum likelihood on observed answers, positive on ties.
Freeze every graph byte at 16, refit both heads from scratch
and give every method a separate fresh 32 fit. No selecting
between programs at deployment. Each buyer and each fit including
head has five CPU seconds, one thread, 512 MiB. Score a miss
at zero.

Quality is one minus mean absolute probability error divided by
.8, or one minus mean absolute signed-level error divided by
16. Target .95. The useful gain of .03125 above the original
predictor corresponds to reducing absolute probability error
by .025. Report exact levels and the last six steps. Use the
[same simultaneous allocation and harm controls](../conduit/plan.md).

## Learning decision

First test identifiability and its limits, representability,
unchanged and recoded controls, blind and adaptive evidence,
a fixed library, random generation, likelihood and posterior
solvers, replay and privileged deployment. Retain the strongest
conventional rival. A real ceiling at a required deadline retires
the source. If there is headroom, **learn a choice of updates
from their consequences on new orders**. Use disjoint experience
with shorter memories. No reference gains, true state, probabilities,
optimal actions, solver labels or hidden policy enter training.
The candidate grammar may wire delayed loads, condition writes
on feedback and combine several loads. Reproduce the same fit
without learned proposals and with exchanged feedback. Show
the incremental contribution of training, separate from the
hand-designed queue and fitting code. Hold both full policies
out of practice. Test uncertainty over update and assignment
separately. At most two substantive learner revisions.
