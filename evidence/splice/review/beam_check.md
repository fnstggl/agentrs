# Independent synthetic check of assignment search

From the evidence directory, use a C++17 compiler and the existing CPU
numerical environment. An alternate native library can be selected with
`FUTURE_FIT_LIB`.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
c++ -O3 -std=c++17 -shared -fPIC lab/future_fit.cpp -o lab/_future_fit.so
python -m unittest splice.review.test_beam_check
python -m splice.review.beam_check
```

This review uses synthetic words, masks and probabilities only. It includes
a fresh, untrained network for a naming check. It reads no grading examples,
trained tensors or assessment output. The standalone Python reference
represents a partial table as a variable-length tuple of known and missing
returns. It constructs the eligible pairs by intersecting observed suffix
dictionaries, excludes already purchased extensions and reproduces the
partial, complete and term-removed scores. An additional check walks every
complete table from reset for each word and suffix and sums contributions
with `math.fsum`. The reference preserves the order of additions in the
native assignment loop for the separate exact binary64 comparison.

## What passed

On 55 synthetic runs all generated tables, ordering, native scores and 12
work fields agreed exactly. The runs covered short feasible and inconsistent
inputs, both priorities, the three scoring choices, the size boundaries,
and four synthetic runs using 16 or 32 words, alphabet three, four states
and width 48. Totals were 18,131 partial or complete evaluations including
the initial tables, 7,043 rejected trials, 3,790 cuts and 2,399 complete
proposals. The largest discrepancy of a native score or the vectorized
rerank from the direct sum was 1.39 × 10⁻¹⁶. The eight tests also cover
input rejection, masked terms, changed late outcomes, stable ties, symmetry
and failures after pruning. An earlier wrapper accepted nonzero upper pair
entries in both paths, which caused disagreement because the native loop
reads the strict lower triangle. Shared validation now rejects those inputs,
bad shapes, nonfinite values and invalid evidence. Fractional table cells
are now rejected before conversion to integer.

For every one of the 26 unpruned runs, the complete support matched
independent enumeration of reachable consistent tables up to state
renaming. The comparison canonicalizes by breadth-first traversal from
reset. The unary oracle uses the exhaustive chain followed by each possible
back edge. This concerns reachable transition tables. Many can have
identical output behavior. Only a single majority-filled decoder is chosen
per table. Full proposals are collected before cutting the next partial
beam. They can occur at only one depth per state count, with at most
width × states trials per depth. This explains the wrapper capacity of
width × states².

The default call priority uses the number of blocked histories. The
alternate uses the number with a final call pending, then total blockers.
A bonus of 65 dominates any difference in total blockers for at most 64
rows. Both favor the smaller cell index on ties and continue with the
smallest missing cell when no history blocks. Sorting by length then word
is a separate caller action. It can change the first-label and first-seen
event normalization supplied to a neural predictor. A pooled comparison
therefore changes more than just the call priority.

Counters for joined pairs include all equal assigned endpoints, and future
counts include determined terms even if the multiplier is zero. Edges count
attempted continuation calls. Early rejection stops processing later words.
These counters measure work and do not imply equal nonzero supervision.

## Adversarial results

* A width-one default search lost all 18 compatible reachable tables for a
  six-row binary example. Terminal-first search returned three. The unpruned
  result and the empty result on contradictory copies distinguish beam loss
  from impossibility. The search primitive permits duplicate observations,
  while the neural encoder expects distinct words.
* Exchanging binary letters preserved all 92 reachable hypotheses after
  transporting the full result. Width one returned four hypotheses in one
  orientation and none in the other. Event order resolves blocked-call ties.
  The untrained network's forecast respected a simultaneous letter exchange
  with every symbol present.
* Complemented labels and forecasts preserved ordering on an odd-size
  example. The balanced example selected different winners because the
  fallback decoder fills unknown states with zero in both orientations.
  Its full compatible tables were unchanged.
* Native ties mean exact equality after binary64 summation. For observations
  00 → 1 and 11 → 0, two candidates have the same mathematical numerator
  14 over denominator 24. The native order puts the three-state table
  `[1,1,2,1,0,1]` first at 0.5833333333333334 and the two-state table
  `[0,1,0,1]` next at 0.5833333333333333. The vector rerank gives the
  latter value for both. The input probabilities and scores are in
  `beam_check.json`. Primary selection uses the actual native order. A
  diagnostic rounded cross-ranking can resolve ties differently.

These are implementation checks and counterexamples on constructed inputs.
They supply no estimate of how often a tie or failure occurs on an actual
panel and no evidence of learned improvement.
