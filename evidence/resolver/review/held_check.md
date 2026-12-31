# Checking the learned projections before grading

Run from the evidence root with the one-thread settings of the practice
reader, NumPy 2 and a C++17 compiler with unsigned 128-bit integers. The
first compile supplies the tested implementation's floating-point table.
The second builds the separate verifier. The output JSON is the original
four buyers. Additional archived buyers can be passed as positional names.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p work/.cache/resolver
g++ -std=c++17 -O3 -shared -fPIC resolver/product.cpp -o work/.cache/resolver/product.so
export VERIFY_THREE_LIB="$PWD/work/.cache/resolver/three_check.so"
g++ -std=c++17 -O3 -shared -fPIC resolver/review/three_check.cpp -o "$VERIFY_THREE_LIB"
python -m unittest resolver.review.test_held_check
python -m resolver.review.held_check
```

## Evidence and projection

The previous practice check covers the fitted priors. Here the only
observations conditioning each estimator are the paid prefixes. For a
three-version rule, fix route position A and count its ordered partners
B,C by their mismatch masks, grouping identical masks. Reject a common
miss at any price. If the union of misses has size u and the three
individual counts sum to s, there are 2u−s prices at which two routes
fit. The product of match counts is 3^(n−u) 2^(2u−s). Sum this over
ordered B,C with multiplicities, then divide by 120³ 3^n to get the joint
mass of A and the prefix. Position exchangeability gives the next vote
mixture. Check the likelihood ratio from one price to the next against
the independently accumulated predictive mass. All 20,480 updates over
5,120 distinct prefix positions agree, including posterior byte hashes.
The maximum ratio discrepancy is below 2.3e−14. The second run through
positions 1–16 is checked by equality of the whole event streams.

The population Gram check uses full pairs of concrete machines, including
their stored flags. Count continuations by all twenty tokens with exact
integers through length 18. Uniform permutations reduce the pairs of
three-format predicates to four intersection sizes. This checks every
entry of the supplied floating-point Gram to 8.33e−16. Use those verified
floating values and the measured NumPy reduction order to resolve machine
ties. Recompute every greedy inclusion and coordinate replacement by
minimizing the candidate-dependent part of k² times expected squared
distance. Check absolute losses separately as d'Gd with d the difference
between empirical and posterior coefficients. In 1,586 of 48,234
argmins an alternative is within 1e−12. Cross-environment ties and
different starts can change discrete choices. None ran out of sweeps.
Six greedy evaluations are charged for each plan, with a second repair
start for fresh. Its sort is separate from counted coordinate comparisons.
The reported triples are nominal unordered triples visited by the
original integrator. They exclude sorting, matrix operations, interpreter
overhead and setup.

All 3,200 fits over four buyers, 3,520 starts, 22,100,394 scored term
placements and 4,160 model records pass. The initial uniform proposal
contains rules 0 and 8, which cannot bind an address. Learned and early
priors always offer 9 and 25. In 160 fits per cap, extending live to
all clauses alters the population forecast in 5 cases at 16 and 2 at
32. Keeping the two proposals and reverting to untrained weights changes
74 and 47, respectively. A different restart with the same prior and
proposals changes 36 and 38. Differences use d'Gd above 1e−12. These are
sensitivity counts without direction or goal labels.

Check ablations by position and rule. Equality-only toggles preserve the
same address, and restore reproduces the original model verbatim. The
vacancy cut changes at least one term in all 96 nontrivial installations
per cap. For a touched live predicate pick two distinct allowed formats,
offer the first with flag one, then the second repeatedly with flag zero.
The uncut vote is one under either 9 or 25. The cut vote becomes zero,
and other affected votes cannot increase on that word. The 64 remaining
control conditions per cap are untouched.

Scope covers tape membership, price accounting, source hashes, rule
probabilities, decisions, recorded finite costs and export term lists,
byte counts and digests. Historical process isolation and clocks are
not established. The separate grade reader covers executable semantics
and outcomes. This reader does not regenerate the buyer, the latent
route tape or held goal labels. The fit is a local optimum of a
posterior approximation objective. A larger search may do better.
