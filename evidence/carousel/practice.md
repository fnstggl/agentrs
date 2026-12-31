# Learning whether two contact edits help each other

On the same adaptive histories the general search at 16 gets
29.54% Yield and 25.68% Dwell. The projected factor method
gets 36.82% and 32.13%. The latter benefits substantially
from a fresh 32 rebuild. No class has reached the ceiling
across this panel. The [information limits](review/carousel_limits.md)
rule out expecting perfect motion recovery early. Preserve all
six schedules including active acquisitions and all late rivals.

## Intervention

A motion table, even a good one, can fail when two commands
act in succession. Generate a graph from a table and a set
of **local** bindings. Begin without any interaction. For a
pair of movers add either a shared comparison routing both
positions back to their current cells or a comparison that
sets their hold cells if previously clear. Multiple comparisons
combine by disjunction within each type. Holds affect the
next tick only. No selector for a whole law inside the graph.
All links are between distinct movers. The typed templates
and motion priors are human supplied. A program with some
edges of each type need not match any supplied law.

Test the policy for installing two links at once. Given the
same table, simulate the unconnected graph, both one-link
changes separately and their joint action. Estimate the gain
in subsequent exact decisions after a fresh offset fit. Learn
the estimate using consequences on later paid experiments.
In particular test if any improvement is already explained
by the sum of single-link effects. The no-edit action is
always available.

## Practice

Eight histories, each 100 batches of 100 independent
installations plus one disjoint batch for validation. Generate
with default_rng([748213,h,b]) for history h from zero,
batch b from 0 through 100. Use the public port with the
same six movers and only four active commands. For each
installation draw a fresh uniform six by four table, uniform
structural law, and display offset, independently. Commands
5–7 never occur. The first two readings are the blank orders.
Buy 14 additional independent five-command orders then predict
eight more before using their replies for credit. Even
batches use uniform commands 0..4. Odd batches use repetitions
of one uniformly chosen active command with a uniform nonempty
binary five-tick mask on the first 14. The last eight always
use uniform commands. All nonopening sites are uniform.
Charge all 24 jobs once, including validation. Retain only
public actions, replies, forecasts, charges and digests.

For each training case take the most accurate direct table
from 32 uniform proposals using the calibrated display. Break
ties by the first draw. Consider all 30 single edits and 32
random pairs, with replacement, from the 420 pairs of edits
on different edges. The fixed action language is the same
at deployment. Use the first 16 jobs for features including
agreement, effect overlap, sensor changes after refit and
true joint versus predicted additive effects on that prefix.
No training target is a program, a hidden state or a law label.
Regress the observed improvement over no edit on these
features by ridge with unit regularization. Include a second
fit predicting single effects and a fit using the next case's
eight replies within the batch as a control. Save statistics
and decision checks at 0, 100, 1,000 and 10,000 cases. No
validation-based tuning. Preserve stopped-and-resumed parity.

At deployment separate whether a useful graph was present
from the accuracy of its forecast. Include fixed table priors,
untrained, exchanged, paid-only and marginal alternatives and
all conventional procedures, holding both paid orders and
initial tables constant within the edit comparison. Rebuild
a new graph and refit for each separate release. Measure the
effect of deleting or rewiring the learned contacts. Credit
only the learned changes in the generation and selection of
bindings, not the supplied operations.
