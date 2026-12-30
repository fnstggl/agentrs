# The feedback now changes the graph, but does not reliably improve it

[Perfect-agreement failures](support.md) · [Planner](channel.py) ·
[Practice integration](soft.py) · [Counterfactual replay](intervene.py)

Only the same twelve procedural training tasks. No return to the public
tables, no gate claim. The procedure was trained in part on these tasks.
This verifies a necessary link, not useful transfer or generalization.

## Conditional compiler

Pass the actual D01 candidates generated at the 15th reading into a
branching planner. Treat identical predictions across the given finite
inputs as one alternative. Assume an observation agrees with the
alternative with probability 0.7 and returns either other label with
probability 0.15. Past evidence weights each alternative by that
likelihood. These are working assumptions. The graphs were selected
on these labels, so their in-sample compatibility is optimistic.
The credibility scores have no independent calibration.

Consider a stop and four possible purchases, each costing .001 accuracy
units. Before a purchase, plan a graph for each possible response. Up
to two inlined candidate circuits, three final slots, original D01
size limits. Enumerate slot assignments to distinct forecast signatures.
Isolate each slot, count its actual votes, then convolve the three-way
categorical distributions of the 16 imagined future responses assigned
to that slot. For each possible reply add that vote only to the slot
which the purchased word will reach. Recompute posterior weights for
the entire circuit. Score the expected fraction correct on the public
goal inputs with the current readout and the fresh later readout, under
the same assumed channel for goals. Use both checkpoints equally.
Choose the best feasible partition per reply, then choose the action
using the expected branch values less the current fee. Ties prefer stop.
The execution callback receives the commitment before answering. Only
the selected graph and refitted head go to deployment. Stop here is at
15, not a surrogate 16 or 32 measurement.

The exact calculation refers to a finite family, conditional independence
and the specified probability model. Unseen forecast signatures map to
zero. Program steps in the bill cover forecast evaluation only. Partition
counts include repeated functions from different component choices.
[Brute enumeration](brute.py) matched ten branch optima and four action
values over 57 distinct maps on a small deliberately contradictory case.
No claim that the prior or independent-error channel is correct.

## What happened when the reply was switched

Identical candidate hashes to the original twelve runs. All 12 produce
a graph vs 3 under the earlier exact consistency rule. Seven stops,
five purchases, four two-component graphs including one stop.
In each purchase replay change only the reply that selects a graph.
Keep the observed reply and the other 31 real training labels for both
fresh readouts. The neutral control uses the graph the planner would
have deployed on stopping, then gives it all the same labels. It does
not save an observation. Reinstating the selected branch must recover
both hashes. Score the same 64 practice evaluation inputs per task.

| Practice seed | Actual reply | Distinct 32 prediction vectors over replies | True branch 16 | True branch 32 | Neutral graph 32 |
|---:|---:|---:|---:|---:|---:|
|0|0|3|22|22|28|
|4|2|2|30|24|21|
|7|2|3|27|24|24|
|9|1|2|35|35|35|
|10|1|2|37|37|37|
|Total|||151|142|145|

True reply beats the neutral graph once, loses once and ties three
times. Uniformly choosing between the two wrong replies averages
146.5 correct of 320 at 32, also above the true branch. The added
labels change 28 predictions in two tasks with a net loss of nine.
Five selected, overlapping practice diagnostics cannot estimate a
population effect. Retain the negative. Do not promote this compiler.

The next mechanism needs an error model that can predict the direction
of these branch effects from evidence *before* selection. A high
predicted level of agreement among related fitted classifiers can reflect
a shared error. Before scaling, compare the sign of predicted versus
measured branch advantage over an unchanged lock on truly separate
practice histories, including a model that all surviving programs miss.
Credit the effect of the newly generated distinction only with matched
purchases, a fixed comparison, a trained reduced-input buyer, and strong
same-prior cold search. Keep all later stages gated.

From this directory as in decision.md:

    python brute.py | cmp - brute.txt
    python soft.py | cmp - soft.jsonl
    python intervene.py | cmp - intervene.jsonl
