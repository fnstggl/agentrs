# Integrating unknown match decisions over both wirings

This conventional rival uses the public family and its supplied
likelihood. It takes all 1,728 input cells and only the purchased
labels. The two mandatory adjudications determine the code. Exclude
both fixture records from inference. After decoding, the prior masses
of installed, independently rewired direct, range and peak are
2/5, 1/5, 1/5 and 1/5. The rewired prior includes the possible identity.

## Likelihood

For a fixed assignment, let c be the public frequency numerator for
a channel's observed level. Let M be the product of c/16 over nine
channels. Let R be (2/5)^9 times the product of (1+24/c) over channels
where the candidate calculation equals the observed value. The match
and mismatch densities conditional on the first report are M R and
M respectively. Permutations prevent reuse of a source channel
within an event. The marginal factors for mismatches are independent.

Every ordinary record contributes M to the assignment likelihood.
A paid match contributes the additional factor R, a paid mismatch
adds no factor, and an unresolved status contributes (1+R)/2.
Common terms for the initial report and the prior probability of
paid statuses cancel. Given the public past and a fixed acquisition
procedure, adaptive selection conveys no extra hidden labels.

## Conventional estimator

* Sum every one of the 362,880 direct permutation likelihoods.
  Keep a separate installed atom. Use 256 systematic draws to compress
  the rewired direct posterior for prediction. The evidence is exact
  up to floating point, while the prediction mixture is sampled.
* For each two-input law, start with all marginal factors and the
  paid-match factors. Each output j and pair of source columns a,b
  has positive weight equal to the product of its match multipliers
  on paid links. Sum all assignments by dynamic programming. The
  state holds the two masks of available sources of equal size k.
  For output k−1 sum its edge weight times the smaller partition
  after removing one source from each mask. The empty state is one.
  Divide the full partition by (9!)² and include the common (2/5)^9
  per paid link. Reverse conditional draws from this table initialize
  two populations of 128 independent particles per law.
* Insert each unknown record once in a randomized order within each
  population. Multiply weights by (1+R)/2, normalize and accumulate
  the log normalizer. Resample systematically when effective sample
  size drops below 60%. Refresh after resampling, at most four records
  between sweeps, and after the last record. A sweep samples each
  incorporated unknown status with probability R/(1+R) and updates
  assignments conditionally on these statuses. Resample both complete
  permutations in random order conditional on the other. Also resample
  the assignment of paired columns to outputs. Each uses an exact
  single-mask partition. Finally redraw both wirings on five random
  outputs jointly using a two-mask partition. Every block preserves
  the target posterior. Effective sample size is a weight diagnostic,
  with no guarantee of mixing or discovery of all important modes.
* Combine both populations with their estimated normalizers and equal
  prior shares of their law. Coalesce identical assignments. The native
  seed is 9390621, with 10 times the law index plus the replicate
  index added for nonlinear populations. Cost counters report evidence
  and work per population. The shared initial partition is charged
  once per law. A status Gibbs count is one particle sweep. A DP
  edge is one weighted term in a partition recurrence. Log evidence
  omits the common terms above. The measured fit CPU includes posterior
  projection and excludes subsequent calls to `predict`.

## Decision and audit

For an independent new report, the unrestricted match probability
is `sum(w M R) / sum(w M (1+R))` using the fitted empirical posterior
weights w. For a still-unpurchased pool report use
`sum(w R/(1+R))` because its marginal observation has already been
incorporated. The returned `pool` contains nulls at paid indices.
Use a natural positive decision at probability one half or above.

For one deployed program, generate 1,024 independent unlabelled
proxy inputs from the fitted predictive distribution using NumPy
PCG64 seed 9390711. The common matching and channel retention coins
generate inputs only. Evaluate the mixture probability on each input.
For each support program average that probability on its positive
decisions and the complement on its negatives, summing over the
entire panel with equal weights. Choose the largest expected accuracy,
first in draw order on ties. The point program receives only a law
and its permutations. Refit its coding separately. The posterior
vote is an unrestricted diagnostic. The finite proxy optimization
does not prove optimality over programs.

Run from the evidence directory on CPU with the project's NumPy.
The native code uses extended-exponent long double for partitions.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export RECONCILE_SAMPLING_LIB=/tmp/reconcile_sampling.so
c++ -O3 -std=c++17 -fPIC -shared reconcile/sampling.cpp -o "$RECONCILE_SAMPLING_LIB"
python -m unittest reconcile.test_sampling
python -m reconcile.sampling_smoke
```

The tests include a family whose assignment sum collapses to 81
choices, a comparison of pool and future conditioning against scalar
likelihoods, reversal invariance, selection and invalid inputs.
The [smoke records](sampling_smoke.jsonl) use independent synthetic
fixtures with seeds 9316001 through 9316004. The eight fits took
0.21–0.50 CPU seconds each in one run. The peak fixture at 16 is a
retained miss. The point and unrestricted vote obtained 412 and
432 correct of 512 on that fixture, against 460 for known wiring.
Those counts are engineering checks only.
