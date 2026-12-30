# What four more probes can identify

Only the public base and first 12 ordered replies from each of the 256
structural panel rows enter this calculation. The first eight questions
have length five and the next four length six. Case metadata fixes the
cohort and labels the output. The method receives neither the repair
class nor the original orientation. Later outcomes and actual rescue
purchases play no role.

## Support and horizon

The finite support joins both legal edit classes. The checker enumerates
over all command names, screens against the paid responses, then checks
possible ring orientations, copy inheritance, minimality, two individual
edge effects and the six-command discrepancy thresholds. Adjacent
redirects must also survive the one-edge equivalence exclusion. Repeated
copies of the same machine count once. Changed machines inherit the
source lamps, including the copy's lamp.

An unchanged machine is included when it fits. This happens on four
prefixes, all of which visit every source state under the unchanged
geometry. An arbitrary refit of that geometry therefore adds no other
machine on this cohort. Generator-legal cyclic relabeling changes the
reset lamp and is excluded by the observations. Arbitrary relabelings
on changed graphs, larger machines and other edits lie outside the
support.

There are 12,371 surviving machines summed over 256 prefixes. Of these
prefixes 97 already identify one machine. For each machine the checker
packs all six lamp observations after reset on each of 4,096 possible
commands of length six. Reset is common within a prefix. **Every pair
within each support has different signatures.** There is no pair giving
identical answers on the entire length-six question space and diverging
later under these assumptions. This result says little about whether
four purchases suffice.

## Four adaptive questions

For each partition choose the probe minimizing the sum of squared
answer counts. Break ties by lexicographic word order. Split on the
full observed trace. On singleton branches probe unseen nonzero lamps
if necessary. Remaining spare purchases can be filled with unused
questions without affecting the correct fitted labels. At a tie after
four questions use the first surviving machine, with unchanged geometry
first and otherwise sorted script bytes. Refit the lamps on the ordered
paid data. On these cases each final leaf scores exactly one machine
correct over all histories. Greedy fully identifies 235 of 256 supports.
The other 21 are listed in `ambiguity.json`. Triples index group,
position and structural cohort with zero for compound and one for nested.

Equal weight per prefix and uniform weight over distinct compatible
machines within each prefix give the following conditional results.
These weights specify a hypothetical decision problem. The generator
can assign different masses, and none of these averages is a realized
panel score.

| Quantity | Greedy with fresh fit | Four-question upper bound |
|---|---:|---:|
| Exact behavior | 99.09366% | 99.99844% |
| Uniform nine-command terminal accuracy | 99.90931% | 99.99998% |

The bounds use only two certificates and are intentionally loose.

## Why no adaptive policy can always succeed

For each certificate follow the branch that receives unchanged replies.
The unchanged machine is index zero. The proof lists nonnegative integer
weights on a subset of changed alternatives, using the support order
above. For every possible question count the weight of alternatives
that would answer differently from unchanged. If the largest weight
exposed by one question is M, four questions expose at most 4M, even
if chosen adaptively. The script verifies this bound over all 4,096
questions. The weights are proof devices independent of the stipulated
uniform probabilities.

| Group, case, nested | Models | Weight | M | Unexposed weight at least | Changed alternatives at least | Minimum terminal disagreements |
|---|---:|---:|---:|---:|---:|---:|
| 1, 10 | 3,145 | 869 | 169 | 193 | 8 | 4,445 |
| 5, 7 | 3,413 | 909 | 185 | 169 | 5 | 8,250 |

The sum of the largest seven or four weights respectively falls short
of the unexposed weight. Thus even if given the additional information
that some edit occurred, the same unchanged-answer branch retains at
least eight or five changed possibilities. For the reported averages,
unchanged itself also remains. At most one surviving behavior can be
exact. If S machines remain and their minimum pairwise nine-command
distance is D, any common predictor must incur at least SD/2 total
terminal mistakes across them. Sum the triangle inequality over all
pairs. The script computes D over every weighted alternative plus
unchanged, a superset of the guaranteed surviving subset. The bound
also holds when averaging over random policy choices. No impossibility
claim is made for other unresolved prefixes.

## Reproduction

From `evidence/`, with Python 3.12 and NumPy, local single-thread CPU
cost was about 21 seconds for the reader and six seconds for tests.
The unrestricted support calculations include over 180 million initial
filter advances and over 50 million model–question traces. This is an
information diagnostic, without a matched inference-cost claim.

```sh
set -o pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m morphism.review.ambiguity | cmp - morphism/review/ambiguity.json
python -m morphism.review.test_ambiguity
```
