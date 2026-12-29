# Spend observations selectively

Development decision after the practice comparison and the six policy
training histories (1376000 + 2000*i, i=0..5). No evaluation rows from
1542000 used before this decision. Do not promote an in-sample result.

Use the batch practice method cal_open as the simpler reference. Train
a decision to buy another measurement or stop inside the graph search.
No observation of future outcomes at decision time. The disagreement rule
picks the row conditional on buying. Charge .003 MSE units per additional
measurement. This is a chosen tradeoff, not a hardware or economic price.

Use 12 fresh histories 1542000 + 2000*i. Five recipients each of compose,
switch and new. The latter combines two subtrees made from the same
operation under a different root, absent from policy training. Same two
function families. No claim to transfer beyond the grammar. Eight common
rows plus up to eight further measured rows from 48. 96 held-out queries.
Separate live execution must reproduce every prefix it uses from an
independently run full trajectory. Only full-trajectory controls and
development labels can see the rest of a trajectory.

Train on the 120 earlier recipients, using the realized error at all
stopping times to integrate expected priced loss. Freeze the average
logit of three nonlinear policies. Controls: training-selected constant
purchase count and maximum disagreement threshold, learned linear rule,
same total purchases reassigned to other recipients, same spend divided
evenly, none and full. Include full passive and the best fixed count from
the test curve as diagnostics. Do not select an operating point on test.

Primary claim requires a positive lower bound for the mean reduction
in priced loss against both the trained constant and crossed assignment
over all recipients. Use paired history bootstrap (5000 draws, seed 233).
Require positive lower bounds vs linear and variance controls for a
nonlinear advantage. Report all three families, early errors above .1,
MSE excluding price, purchase counts and example-cost curves. Any method
that wins only through a chosen price must be labelled accordingly.
The policy generating graphs is still engineered. No recursive gain or
human efficiency inference.
