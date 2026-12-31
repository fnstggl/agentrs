# The learner found a useful delayed write

D09 development hold. Four independent practice histories with two
paired test groups apiece. This [test](deploy.md) evaluates the effect
of learning from terminal flags on smaller installations. It cannot
supply confirmation or independent external review.

## What practice changed

The 64 pairs of write conditions reduce to twelve behaviors. One way
to resolve a collision is to bind the first eligible item and copy
the flag on that event. A second way also copies the flag on a later
offer of that same item. For example a zero flag followed by a one
on the same item has opposite outcomes if the item is accepted.
Neither answer can be inferred from the empty offer. Every practice
history nominated those two computations after 48 and 384 installations.
The extra practice changed their estimated weights. Both behaviors
were expressible by the supplied register grammar. The assignments
and sharing of writes were induced by marginalizing explanations
of observations. There were no target programs in training.

A first set of 48 practice installations reduced future flag log loss
on the remaining installations from .25885 to .23209 bits per reply.
Training on shuffled responses instead gave .26038. The shuffle
synthesizes whole practice histories offline. It moves 11,902 replies
from positions after 16 into earlier positions, so it cannot measure
online predictive ability on the original chronology. The untrained
two-rule baseline chooses constant zero and an unbound last flag
by tie order. A comparison to this arm alone confounds availability
with posterior weighting. Keep the full grammar and fixed proposals.

## Long goals

Quality in percent is 100 times one minus mean squared probability
error. The [full record](result.json) includes all 84 methods. The
table holds purchases fixed to the independent expected-risk buyer.
Each entry gives 16 purchases, then **cold rebuild** at 32. The frozen
32 score always equals the 16 score because only the empty-word coding
can be refitted.

| Proposal and scoring | Choose | Revise |
|---|---|---|
| Learned | 95.101 / 96.509 | 93.915 / 95.671 |
| Untrained, two rules | 86.030 / 85.848 | 86.716 / 87.448 |
| Untrained, full grammar | 93.188 / 95.312 | 92.312 / 94.775 |
| Learned proposals, uniform prior | 93.443 / 95.736 | 94.176 / 95.530 |
| Shuffled practice | 86.816 / 87.107 | 91.970 / 94.510 |
| Address write cut | 79.069 / 77.496 | 86.089 / 85.826 |
| Conventional coordinate search | 95.426 / 96.582 | 94.000 / 95.874 |
| Independent pair search | 95.074 / 96.501 | 94.301 / 95.858 |

The primary learner hit perfect quality on Plain, Flip and Solo here.
It lost at 16 to a conventional procedure in each changed class.
The effect of learning with the candidate set fixed even reverses
direction on Revise at 16. The frozen deficits to ordinary coordinate
search rebuilt at 32 are 1.481 and 1.959 points. All 87,570 paired
contrasts have inconclusive bounds with just four independent practice
histories. Increasing precision cannot turn a negative point estimate
on these cases into a positive lower bound.

The [independent deployment check](review/review_terms.md) found
6,324 changed outputs of 8,192 changed-law goals at 16 after disabling
the address write. The matched sham preserved every output and all
restorations reproduced the original bytes. This diagnoses a useful
dependency. It does not establish an advantage over the comparators.

## Where the error remains

Under the full public prior on the risk buyer histories, uncertainty
about installations alone contributes .04310 and .04775 expected
loss at 16. Learned projections add .00931 and .01024. Independent
pair search adds .00786 and .00878. At 32 uncertainty drops to
.02747 and .03204 and the corresponding projection losses are
.00743 and .00767 versus .00578 and .00619. These are conditional
expectations over new long requests. They do not use labels to
choose an export. The [independent population argument](review/uncertainty.md)
also rules out uniformly precise forecasts before the measurements
have been made.

Practice consumed 49,152 replies and 268,800 actions. The four
EM runs including controls took .438 CPU seconds excluding the
simulator, compilation and offline checking. The risk buyer used
8,673 actions and 54.74 CPU seconds over 40 installations. The
learned comparison suite including all ablations took 29.53 seconds
for 80 fit calls, compared with 13.61 for independent pair search
and 1.29 for the coordinate suite. All methods were inside their
individual caps. See [practice verification](review/practice_check.md)
and [the conventional review](review/review_pilot.md). The summary
first refused a name collision between two random controls. Their
distinct tags and diagnostic risks are both independently verified.

Keep both conventional rivals. [Test the effect of learned
acquisition](acquire.md) using the same model and public forecasts.
Separate a loss from spending the budget on unhelpful orders from
an error when converting a forecast to an executable.
