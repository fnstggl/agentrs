# Conventional support counts and sampled prediction

`prepare()` compiles the C++17 search once into a local cache. Use one CPU.
The Python API accepts up to 32 rows [A,B,winner] with five integer masks
per schedule. The first row must compare a schedule with itself. A tie wins,
so this row establishes output orientation.

* `solve(rows)` returns the recommended graph and counters.
* `bank(rows, size=512, sample=4096, design=512)` returns a distinct subset
  with the recommended graph first. By default, a compatible original score
  takes priority. Set `shortcut=False` to evaluate the changed support even
  when the original fits. Inverted output is only possible under the original
  score. Empty support returns an empty bank and `solve` defaults to the
  original graph.
* `draw(rows, size=4096, seed=70265, shortcut=False)` produces equally
  weighted posterior draws **with replacement**, conditional on a change
  for the normal orientation. Preserve duplicates. Use separate fixed seeds
  for independent rounds. The distinct subset from `bank` includes a
  preferred item and is unsuitable as an equally weighted posterior sample.

## Exact support

Each schedule pair induces a base score difference and an integer gain
for each of 168 signed interactions. A win requires nonnegative total
difference. A loss requires a negative difference, so negate every term
and subtract one. For any assignment of the last three interactions, a
row now imposes a lower bound on the sum of the first three.

Generate the 26,208 possible signed triples of same-shift interactions.
Index each row by 31 bitsets for thresholds −15 through 15. For direct
graphs the second triple is also direct. Admit only first triples ending
before the lowest indexed unordered pair in the second. Thus each direct
graph occurs exactly once. For delayed graphs there are 209,664 possible
signed oriented second triples. Exclude the three underlying pairs from
the first triple, leaving three disjoint same-shift interactions. Each
delayed graph again occurs once. Intersect the required bitsets and count
set bits. The scalar and vector paths group bits into the same blocks.

Without informative observations, there are 24,111,360 direct and
3,857,817,600 delayed graphs. Under equal changed-family mass, uniform
edge sets and signs, and uniform delay masks and orientations, the
posterior weights of consistent graphs are proportional to 160 and 1.
The factor 160 is the product of 20 masks and eight orientations. Counts
condition on actual purchased comparisons. No model frequency for an
unchanged task is inferred.

## Sampling and decision

Cumulative counts by second triple provide an exact rank index. The
reader resolves selected ranks by repeating the relevant intersections.
For `draw`, sample ranks independently in each family with replacement.
Undo rank sorting by a random permutation, then choose the next family
with probabilities proportional to the two posterior masses. For
`bank`, select up to the sample limit in each family uniformly without
replacement. Give each sampled graph its family's total mass divided by
its sample count. Generate independent uniform ten-shift pairs. Choose
a sampled graph maximizing mean weighted agreement with these sampled
predictions. Ties use the lexicographically first edge code, in unordered
pair order, same then forward delayed then reverse delayed, negative
before positive. Fill other returned positions by a stratified sample.
`agreement` and `vote_agreement` are in-sample design estimates for the
chosen graph and the per-question majority. Neither is a certified bound
on future accuracy. An exact count does not make the decision exact.

The counters include indexed triple evaluations, threshold unions,
bound checks, rejected triples, 64-bit word intersections, disjointness
masks, popcounts, rank reconstruction passes and design predictions.
They exclude some setup, sorting, random draws and serialization.
They do not imply a fair comparison of wall times.

## Ambiguity and verification

Any one interaction can be isolated by activating its pair once together
or in consecutive shifts. Compare to a schedule containing only one unit.
Three isolated appearances on the right force a win only for a positive
target contribution. Two appearances force a loss only for a negative
contribution. Zero padding preserves both probes at ten shifts. Thus
distinct legal graphs differ on some legal ten-shift comparison.
A deterministic buyer has at most 2³¹ transcripts after 32 observations
with a fixed initial tie. Even perfect choices cannot guarantee recovery
of every delayed graph. This argument concerns all-input behavior.
It gives no practically significant lower bound on error under random
future comparisons.

Run beside these files with Python and g++.

```
python -m unittest test_duo_inverse
python duo_fixtures.py | cmp - duo_fixtures.json
```

The tests impose selected interactions, recover exact combinatorial
counts, enumerate possible sixth edges independently and check support
draws, boundaries and controls. The fixtures use four independent
synthetic draws, each in both delay conditions, plus 256 new comparisons
per draw. They use `shortcut=False`. No pilot cases enter these checks.
