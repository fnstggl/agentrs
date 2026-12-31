# Predicting whether a preview is still resident

D09 development. In the [nested renderer](../palette/decision.md)
a paid output could always be traced to a particular earlier
command. Here a mistaken eviction changes the interpretation of
later observations. Can experience with simple histories teach a
learner to construct the right update and infer a coherent set of
footprints from evidence with multiple possible explanations?

This local simulation models reopening previews in an editor.
A file identifier reveals neither its size nor the space available
to previews. A client would like to predict when an expensive
reload is likely. There is no interaction with an actual cache.
This differs from [stream compression](../bitcost/plan.md).
Hits can change the order of future evictions, and an entire
session shares one random resource limit.

## Contract

An order costs one reset, sixteen file requests in 0..19 and
one request for the vector of sixteen displayed bits. All inputs
are chosen before any reply. A bit tells whether the requested
file was already in memory immediately before that access, with
one possible shared display reversal. There is no unpriced
state across orders. No size, amount of free space or rule name
is public. Pay for all 16 or 32 orders. The first two are
sixteen zeros, then the alternating pair 0,1 repeated eight
times. Buyers are common across arms of each solver comparison.
At 0 through 16 primitive moves there is no label yet.

Each changed device has twenty independent file sizes uniformly
in 4..8, fixed for all uses. For each order the available space
is drawn uniformly from 16,17,18, fixed through the order.
Start empty. On a miss evict the oldest remaining entries one
by one until the new file fits, then insert as newest. On a hit

* Arrival leaves the insertion order alone.
* Recent moves the requested file to newest.

File identities differing in name always refer to different
files. Every two fit. Five cannot fit. A hit cannot evict an
item immediately. The order of removals can nevertheless change.
The controls bypass storage. Keep and Invert indicate immediate
repetition with direct and reversed coding. Rebind uses the
other existing input, equality to the file two requests ago.
An absent predecessor never matches. Use the same reversal fit
as the other changed cases.

The original two features cannot separate the final requests
in 0,1,2,0 and 3,1,2,0 when the first three fit and differ.
To distinguish the twins, keep revisiting one file as new ones
arrive. For instance use 0,1,0,2,0,3,0,4,0 then seven more
zeros. Recent always hits on the returns, Arrival must miss
at least once. A query that never revisits a resident file
cannot cause a difference in ordering. The first two purchased
orders for the structural twins are identical.

## Draw and score

Use eight paired development groups 752100..752107. Reserve
752200..752207 for recipients and 752300..752307 for late
exposure. Use default_rng(g) for the 20 sizes in index order,
then one integer reversal in 0..1 shared by Rebind and the
structural twins. Independently use default_rng(g+100000) for
the 32 integer capacities, in 16..18. The identifiers and
random streams are never passed to a solver.

The target is the **probability of a displayed hit bit** over
the three possible capacities in a fresh session. Score one
minus mean absolute probability error. Evaluate 256 fresh
sessions of length 32. With default_rng(g+1000000) first
draw a 256 by 32 matrix of fresh uniform integers in 0..19,
then a matrix of uniform floats, then uniform integer lags
in 1..6. At a position with float below .7 and sufficient
history, copy the request that many ticks back in the same
session. Else keep the fresh integer. Report all ticks, last
eight and exact sessions. Target .95, useful improvement
.0625 over no growth, equivalent to one unit of probability
error per sixteen requests. Preserve [prior harm, sham and
simultaneous bounds](../conduit/plan.md).

An emitted D01 program returns an integer in 0..3, interpreted
in thirds. No answers indexed by a request sequence. Only a
display flip is fitted by minimizing summed absolute error
against paid observations, retaining direct on ties. Refit
from zero at 16 and 32 with unchanged graph bytes. Also fit
from scratch with all 32. The diagnostic true renderer gets
the identical display fit. Allow five CPU seconds and 512 MiB
per buyer, and separately for a solver including its head at
each deadline, one numerical thread. Score cap misses zero.

## Decision

First test legal probes, representability, ambiguity, a fixed
blind buyer, an adaptive buyer, independent conventional
inference and cold reconstruction. In particular use the
likelihood of a **whole trace** marginalized over capacities.
Keep the all-sizes grammar with both update rules available to
all solvers. No withholding a strong method, zero-error data
or easy cases. If the study saturates, retain the sentinel.
The pilot measures feasibility only.

If the pilot leaves room, learn from paid interactions on
shorter sessions under a single fixed limit at a time. Hold
out uncertain per-session capacity in combination with
ordered eviction and longer reuses. Test the same update and
weight proposals with matched exposure, without feedback,
freshly pooled, and against strong constraint inference.
Distinguish learning to infer sizes from learning to construct
an eviction update. Only passing one of a supplied pair of
algorithms to a new recipient cannot by itself earn structural
invention credit. Keep this panel through at most two revisions.
