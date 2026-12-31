# General competitors on the five-tick tapes

Reconstruct from scratch on both the first 16 and all 32. No
recipient information, future observations or search weights.
Take offset (first reading − 2) mod 7. Count a disagreement
with the unrotated observations as one plus a quarter of the
absolute difference. Test the base graph in every method.
When the base fits perfectly and the offset is 0 or 1 keep
it immediately. Include this test and every proposal in cost.

The fixed library uses 2,048 uniform independent command
tables per mode with default_rng(401105). Fresh random uses
default_rng([401106,n]) and 23,040 per mode, the same total
proposal count per mode as the search below. Select the
first minimum loss, with the base first. Use the same
command support and uniform response prior for fresh search.

Per mode initialize 256 independent tables and track a
population from inverse temperature zero through .25, .5, 1,
2, 4, 8 and 16. Use default_rng([401107,n]). Resample
systematically at each change, accumulating log mean weight.
At each new temperature, propose 10 single-entry changes
then two pairs of distinct entries, drawing one of the two
other step sizes uniformly at each position. Use Metropolis
acceptance. This totals 21,760 evaluations per mode including
the initial 256. Add 1,280 independent restart candidates
per mode to test for a missed paid optimum. Keep the first
overall minimum as a separate decision. Preserve minima,
accepted counts, duplicates at the end and pre-decision
proposal digests. An additional choice uses the final
samples to predict 128 synthetic longer observations, 64
per length with the goal law and default_rng(401108).
Use softmax of the mode log weight estimates. Among final
particles and the best paid solution, take the most
frequently agreeing against this forecast, first on ties.
Do not grant it more field data. Include an identical reset
as an audit. These approximate draws have no guaranteed
mixing or posterior accuracy. Retain stronger competitors
and separately charge the independent factor search.
