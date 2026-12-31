# Revision one — keep the learned relation score during search

On Plain, at 16 the predicted layouts before refinement
score 70.97 and 70.69 percent when selected by public error.
The final selections drop to 70.04 and 69.28. The best
unselected final proposals average only 71.40 and 71.11,
and none meets .95. On Active, the Protect fresh layout
at 32 drops from 76.54 to 73.72. An initial hint helps,
then a long search on noisy reports can lose it. This is a
proposal and a survival problem. Better ranking alone cannot
select an adequate solution in the original bank.

For the same starts, pair forecasts and swap budget, test
retaining the predicted log score of each ordered relation.
Give it weight .35 in mismatch units during local moves.
A whole-script log likelihood increment is about 2.2 per
mismatch. The pair evidence reuses those observations and
is correlated across keys. Treat this weight as an engineering
choice. The result is a search criterion, not a posterior.

Independently vary using this criterion to propose exchanges
and to select a winner among completed searches. Include the
starting proposals themselves as a control. For each path
track the fit, relation score, exact proposal and paid loss.
Use the same stream of proposed swaps and acceptance uniforms
across differences of criterion. Keep matched runs with
shuffled training feedback and without learned information,
repeat from reset and retain the same propagation deletion,
renaming and restoration from [the initial study](intervention.md).
Use Plain and Active throughout, all controls and the fresh
32-order comparisons. No change to the buyer, trained models,
thresholds or reference algorithms.
