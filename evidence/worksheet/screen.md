# Veto test for hidden conditional expressions

Use every group and the [two fixed buyers](plan.md) and [adaptive
buyer](reach.md) as written. Count the formula generation prior
uniformly within each of the five classes and give classes equal
weight. Present each class separately. Primary changes are current and
history with equal conditional weight. The two inversions have the same
structural prior mass. Do not count a reversed code as an identification
of a different law.

1. No growth copies column zero. Simple copies the column with the
   most matches on paid rows.
2. Greedy attempts one top-down tree per time law. Try all unused
   comparisons at each node and estimate cost by the best copying
   column in each branch considered separately. Choose lower index
   ties. At leaves use the best *joint* assignment of eight different
   columns. Pick between the completed trees and the simple candidate
   by observed errors, simpler first on ties.
3. Search the supplied grammar by joining disjoint halves. Count
   compatible ordered assignments when possible. Cap 200,000 top
   joins per law. Solve 16 from scratch and separately 32 from
   scratch. Return up to 128 compatible samples across the two laws.
   Always include simple when it fits. On this prior a simple match
   has overwhelmingly higher weight than a particular tree. Give
   it priority. Archive both counts even on controls. Use greedy
   fallback on an empty result after a cap and flag all unknowns.
4. Compare taking the first sampled tree with choosing the sampled
   tree having the highest agreement with the average sampled
   reply distribution on 32 independent unlabelled 24-row workbooks
   from Random(1552901), no grading queries. Include all competing
   wirings with their sample multiplicities. Conditioning on observed
   inputs does not give an adaptive buyer extra information if its
   choices were determined by the visible past and independent coins.
   Complete counts plus a subsample do not imply an optimal decision.

Score all programs on the same rows, commit each lock before scoring,
record CPU, wall and process peak. Reuse deterministic program
execution on identical bytes for judging, separately from construction.
Keep acquisition and calibration receipts. Distinguish measured
success from all-input equivalence. If all optimal programs are
identified there is no useful learning test. Also test whether the
strongest control can already force a tie, or has too little possible
gain for the intended experiment. No sealed panel or gate claim.
