# Conditioning on the ordered history

This conventional challenger uses only the paid prefix. It estimates the distribution of sizes and eviction order, then emits one executable assignment. The second-stage decision uses simulated future requests from the published law. It has no development keys, goal arrays, other solvers' decisions or hidden device draws.

## Reduction

Normalize by the first displayed bit. For each ordering keep, newest first, a list of distinct identifiers. Recent moves the requested identifier to the front every time. Arrival does this only on an observed miss. Every reachable resident list is the longest prefix fitting the capacity.

The statement follows by induction. A move on a resident hit changes only the order within the fitting prefix. On a miss put the new entry first and remove the oldest resident entries until the list fits. If an eviction occurred, adding back the first excluded item would exceed capacity. If none occurred, an old excluded item still cannot join the old residents and the new one. Even when the incoming name was itself the first excluded item, it could not have been added without eviction. Thus old nonresident entries do not need a separate ordering hypothesis. Five names cannot fit, so only the first four matter.

Given the preceding observed hits, a request in position one or two must hit. A request beyond position four must miss. For positions three and four the prefix sum of sizes determines the answer. Collect the sums on hits in H and on misses in M, ignoring the compulsory answers after checking them. The number of compatible capacities for this **entire** order is

\[
\max(0,\min(18,\min M-1)-\max(16,\max H)+1).
\]

An empty set contributes no bound. Induction gives the converse as well. If the same capacity satisfies all tests, every replayed hit equals its observation. Multiply the counts across orders for the unnormalized likelihood. This preserves the common capacity within each order. Each integer multiplicity through 32 fits in 64 bits.

Nonzero support requires each hit sum ≤18, each miss sum ≥17 and every hit sum strictly below every miss sum in that order. Cancel common terms. For each resulting signed inequality, subtract its minimum over the current integer box from the upper bound. A negative residual proves infeasibility. Otherwise the residual limits how far any individual term can move away from its minimizing endpoint. Iterate to stability, branch on an unresolved size and repeat.

For a fixed ordering, two size vectors predict the same probabilities on **every** session exactly when the three capacity tests agree for all 1,140 triples and 4,845 quadruples. Sufficiency follows from the reduction. For necessity, request each name of a differing subset once and then return to the first. The hit threshold is monotone in capacity, so different threshold patterns have different mean hits. One can pad the remaining requests arbitrarily. In particular every assignment in {7,8}²⁰ makes exactly two names fit. Universal size recovery is impossible.

## Work and decisions

Count at most 2,000 nodes per mode during acquisition and 130,000 during a fit. If the traversal stops, replace its prefix by 384 or 8,000 independent branch samples respectively. Each path chooses a uniform integer from its current propagated interval. Weight completed paths by the product of those interval lengths and their capacity multiplicities. Dead paths contribute zero. A failed sample set falls back to the enumerated prefix with a flag. An empty combined set under a cutoff uses interval midpoints with a separate flag. These fallbacks have no posterior interpretation.

The `complete` field applies to both structural enumeration trees. When complete, `collected` counts all compatible assignments. Otherwise it can include duplicate samples. Aggregate masses use floating point. Effective size is the inverse sum of squared normalized weights before resampling. Systematic resampling limits decision sets to 112 or 768. In incomplete cases symmetric Metropolis size changes, paired offsets and swaps use 12 or 48 proposals per representative. These finite approximations give no exact posterior guarantee.

The third order revisits zero between fresh names to distinguish the orderings. Later choices optimize mutual information between a representative assignment and the whole sixteen-bit reply. Each proposal groups equal replies across assignments and all three capacities. Subtract mean conditional capacity entropy from the reply entropy. Proposals use independent triples, overlapping triples, and predicted eviction histories, followed by mutations of a short list. A normal search scores 384 proposals and replays the winner for marginal predictions. A single remaining representative requires just one proposal. The three fixed openings and all later orders carry pre-reply commitments. Controls receive the same number of paid calls.

For a fit, score the peak-likelihood witness, posterior representatives and rounded mode means on 128 common simulated sessions. Compare the three-capacity predictions by absolute error integrated against the representative distribution. Refine the winning assignment by individual and paired changes. It may have zero likelihood on the paid prefix. The reported `issued_multiplicity` exposes this. A unique representative needs no projection search. Even complete counting gives no claim to a globally optimal projection. The display sign is fitted outside the challenger.

## Disjoint checks

The independent list simulation in `rival_check.cpp` compares 1,125,000 full capacity-specific traces with the reduced likelihood. It tries every size assignment on six names, fixing fourteen unused names. Both orderings produced 325 feasible assignments in their respective examples, with total multiplicities 1,744,596 for Arrival and 5,324,133 for Recent. The test compares each weight and each enumerated witness.

The single separate fixture in `rival_check.json` gave 36,090 complete Arrival explanations at 16 orders and one for Recent. The Arrival decision differed on five sizes, the peak witness on nine. Both modes had one exact explanation at 32. Local acquisition used at most .445 CPU seconds and the longest decoder call used .176 CPU seconds. Peak recorded process memory was 13,724 KiB. This is a feasibility check with no held-out performance claim. The tests also exercise both control signs and all 3 × 5⁵ settings of the timing witness.

From the evidence directory run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p work/.cache/residency
g++ -std=c++17 -O3 -march=native -ffp-contract=off -shared -fPIC residency/review/rival.cpp -o work/.cache/residency/rival.so
g++ -std=c++17 -O3 -march=native -ffp-contract=off residency/review/rival_check.cpp -o work/.cache/residency/rival_check
work/.cache/residency/rival_check
python -B -m unittest residency.review.test_rival
python -B -m residency.review.rival_check
```

The native library can also be set through `RESIDENCY_RIVAL_LIB`. Clock and memory figures vary. Close numerical choices can depend on the compiler and math library.
