# The price of seeing one version

These are population calculations for independent uniformly chosen support sets, independent per-call version draws and an independent goal. All claims concern the model. None conditions on the realized eight installations. No pilot labels, goals or checkpoint outputs enter these checks.

## Bounds for every adaptive buyer

Here loss is the expected squared error against the true flag probability, equivalent to excess Brier risk. Each result applies separately to Choose and Revise, even if the solver knows which law and coding it faces.

| Purchases | Simple risk floor | Stronger risk floor | Quality ceiling | Maximum probability of recovering the exact whole function |
| --- | ---: | ---: | ---: | ---: |
| 16 | .02529864 | .02767405 | .97232595 | .04571911 |
| 32 | .00168202 | .00170590 | .99829410 | .87938224 |

The first row applies equally to the frozen 32 result. The allowed head uses only the original empty reply. The 32 row permits unrestricted reconstruction. A population expectation need not hold for a particular sample, and exact-function limits leave open many possibilities for threshold hits. Even probabilities one third apart can share a hit at the exact midpoint.

### Give the learner additional information

Reveal the entire sequence of version indices. Fix any internal randomness, including independent practice. Each path's prior is uniform on 120 three-format sets. For any fixed history the words are known. Every observed bit constrains just the path assigned to its call. Thus the set of compatible triples is a Cartesian product even with feedback. The conditional version sets remain independent and uniform in their respective cells. The posterior squared error of the best forecast is the sum of the three conditional variances divided by nine. This allows arbitrary real predictions.

Call the single-version response functions f. Use the inner product over random goal words. G(j) is the expected product of two functions with j formats in common under the same law. Two bound-last rules read the same flag precisely when their first eligible positions coincide, so the two same-law kernels agree. The reader independently tracks which keys are bound and whether the two flags currently refer to the same position. Conditional products are 0, 1/4 or 1/2. G(3)−G(2) is about .124906. This is half the smallest squared distance of distinct functions.

Fix the other two supports and all tags. If one path receives k of the n optional calls, its possible supports partition into at most 2ᵏ response cells. Other calls add no further branch for this path. For a cell of size m the variance is at least (G(3)−G(2))(1−1/m) by averaging pairwise squared distances. Averaging over the uniform 120 choices, then over K distributed Binomial(n,1/3), gives the simple risk floor

```
(G(3)−G(2)) E[max(0, 1−2ᴷ/120)] / 3 .
```

This accounts for the fixed opening by using n=15 and 31.

### Exact cell optimization

For the sharper calculation, independently minimize the cost of a family of each possible size. A family is a set of distinct three-format supports. Its cost is its size times the variance of their response functions.

A shift replaces a larger label by a smaller absent label in every support where the replacement is outside the original family. Total Gram similarity cannot decrease. Two changed supports keep their overlap. Among unchanged supports, those containing just the larger label must have their shifted partner present, and opposite changes in overlap cancel between partners. Any remaining unchanged support can only improve or preserve its overlap with a changed one. Iteration terminates by decreasing the sum of labels. The resulting family contains every coordinatewise smaller sorted support for each support it contains.

The reader enumerates all 252,586 such families, including the empty one. On adding a support it accumulates the sum of G(3) minus G(overlap) over earlier members. Twice this sum over unordered pairs divided by family size gives its cost. A second dynamic program minimizes the sum of the best costs over cell sizes totaling 120 with at most 2ᵏ cells. Allowing incompatible partitions in this minimization is favorable to the learner. Divide by 120 and average over the same tag counts. For k≥7 use zero. All optimization uses integer arithmetic with common denominators.

### Exact-function recovery

Exact population probabilities for a singleton positive and then a zero on j followed by a positive on i give the marginal for i and its intersection with j by subtraction. Repeat the last token to reach length 12 without changing these functions. The reader stores two bits per pair count and finds 295,240 distinct signatures for the 295,240 unordered triples with repetitions. Consequently exact prediction on all longer words implies identification of the unordered triple. A paid call supplies only one random bit.

Sort the three optional tag counts as a≤b≤c. Give the other supports to the observer, leaving one, two or three paths unknown. Each answer leaf recovers at most the permutations of those unknown paths. The upper bound on conditional exact recovery is the minimum of 1, 2ᵃ/120, 2·2^(a+b)/120² and 6·2ⁿ/120³. The last column averages over the multinomial tag counts. This also shows why a universal deterministic guarantee fails. Two installations sharing a single version can both follow that version for every paid call with positive probability.

## What the questions can hide

* The triples (012,345,678) and (013,245,678) agree on every single-format query under either known mechanism. Offer tokens [0,5]. The first format blocks the positive flag of format 2 in the first installation. The two probabilities are 0 and 1/3.
* Reverse the two flags on repeated format 0. For [0,1] Revise gives its support probability and Choose gives zero. For [1,0] their roles exchange. If every word uses distinct formats, all evidence is identical under these two mechanisms with paired sets.
* A Solo installation and a Choose installation with all three versions identical have identical responses to every intervention. The latter occurs with probability 1/14,400 conditional on Choose.

To quantify these limits, group the ordered triples by the ten marginal counts. Work with one representative per permutation of the formats. Enumerate the first two sets and infer the required third from the residual counts. Weight by the number of permutations of the count vector and by the number of ordered triples it admits. Even giving all exact counts, the average within-vector variance is **.01618563** under either known law. This lower bound applies to any sequence of single-format words, including the coverage prefix at 16.

Giving the three sets but hiding a fair choice of Choose or Revise leaves **.04080916** excess for a buyer using only distinct-key words. This is one quarter the expected squared distance between the two mixture functions. Under coverage, the ten conflicting repeats all fail to reveal Revise with probability r = product of (1−count/3) across the formats. Its prior mean is .01063127. The remaining signed responses have the same likelihood under the two laws when sets are given. With equal prior laws this leaves the average of r/(2(1+r)) times that squared distance, or **.00078191**. These bounds condition on different information and are not additive.

## Reproduction and checks

Run from the evidence root. The reference check uses the normal build of `work/.cache/resolver/count.so` from `resolver/count.cpp`.

```
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m resolver.review.uncertainty
python -B -m unittest resolver.review.test_uncertainty
python -B -m resolver.review.reference_check
```

[The limits](uncertainty.json) use only the Python standard library. [The reference checks](reference_check.json) compare the native posterior and three 256-choice menus with a full ordered 120³ tensor per mixture law on synthetic prefixes. They include both orientations, the 32-bit mask boundary, and a separate direct check on the .4/.2/.2/.2 law masses at opening. The divided probability equals 9/2 times the probability of a one followed by a zero for two independent draws within the same installation. The information calculation agrees. The tests also exhaust all pairs of supports and length-three words for three formats.

The public emitter supplies program bytes. A separate typed interpreter, the public batch executor and direct word logic agree on 8,677 words for each of eight graph fixtures. This includes every word through length three, both display signs, duplicate supports, and 256 synthetic longer words. Opposite-coding predictions always miss. This does not audit deployment timing, a full posterior search trajectory, learner training or the realized pilot.
