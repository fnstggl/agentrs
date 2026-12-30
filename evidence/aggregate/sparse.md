# Conventional sparse fit to aggregate replies

The [solver](sparse.py) receives the same paid transcript used by the other competitors. It chooses a single law and eight distinct ordered triples. Only the code orientation comes from the two opening measurements. The procedure has no acquisition capability, private labels, panel identifiers, or test inputs.

## Search

1. If identical final masks have different readings, eliminate both static laws. Otherwise try every one of the 75,582 possible plain multiplicity profiles on twelve channels. Filter progressively with the observed counts. Prefer an exact plain solution when available and maximize the number of compatible named wirings within that law. With kᵢ uses of first channel i, the mass is the product of choose(110, kᵢ). Unused second and third indices are assigned canonically.
2. For each remaining law simulate the 1,320 single units on the non-opening words. Eliminate incompatible units at zero or eight readings. Group identical binary response signatures. Keep each group's multiplicity as the cap on its use. Returning one representative list can discard different future behaviors even within a signature.
3. Rank partial supports by a regularized covariance distance. With unit mean μ and covariance C across the dictionary on the current observations, score the sum of centered signatures against y−8μ in the metric (C+0.025 I)⁻¹. Expand at most four slots, rejecting a residual count outside the remaining capacity. The [native beam](sparse.cpp) uses rounded integer linear and pair scores at scale 1,024. Retain at most 3,000 times the budget multiplier before depth four and 12,000 times at depth four.
4. Index all legal two-unit signatures by their exact sum, with an XOR plane and an AND plane. For a four-unit residual filter out impossible atoms, rank the survivors by conditional distance and consider pairs among the best 96. Look up each complementary pair in the full index, verify matching planes and enforce multiplicities. Try both high-ranked and more widely spaced beam starts. Keep at most one new exact solution per attempted prefix and up to 24 distinct supports. The pair trial ceiling is 2,500,000 times the budget multiplier.
5. If no exact completion was found, try up to 128 times the multiplier in spaced-out beam starts. Greedily fill the missing slots and optimize one unit at a time for up to five passes. Keep the lowest measured squared count error. This phase cannot certify a global optimum. An empty bank falls back to the first eight plain switches.

Between select and store prefer lower observed squared error. Break equal losses by lower regularized Gaussian score from the paid count covariance. Within a law project a soft estimate of conditional counts onto the surviving hard candidates by minimizing expected squared discrepancy on a fresh uniform eight-press input. The soft weighting is a regularized maximum entropy fit of unit response means to y/8. More precisely, the dual minimizes log-sum-exp over centered eligible signatures x−y/8 times a vector v, plus ‖v‖²/1,024. Newton updates have bounded backtracking. The resulting normalized weights sum to eight. This heuristic does not integrate the exact posterior over legal wirings.

## Exact moments for the tie-break

Let a component's per-press update have the affine form A + B M with M its previous bit. For store, A = ab and B = 1−b. Two units have previous mean m and joint moment J. Starting at zero, update

    J' = E[A₁ A₂] + m E[A₁ B₂ + B₁ A₂] + J E[B₁ B₂]
    m' = 1/4 + m/2.

Apply seven such steps. In the last joint update multiply every product inside each expectation by c₁ c₂. For select directly expand the product of the two responses ab + c(1−b). Each conjunction has zero expectation if a switch is required in both states and otherwise has expectation 2 to the power of minus the number of distinct constrained switches. Thus no proxy or hidden word is needed. The moment formula is exact for the assumed input law. Ranking by this soft mean is approximate.

## Accounting and limits

The diagnostic calls the same solver with budget 10. This enlarges the beam, pair-trial ceiling and local-search allocation. The 96-atom shortlist and 24-output cap stay fixed. Order and retained sets can change, and larger search need not improve independent accuracy. Plain profile enumeration alone is exhaustive. A slot labelled `fit=true` matches the raw paid counts before the downstream common refit. No solver result establishes uniqueness. The [information bound](meter_bound.md) quantifies one limitation at the smaller budget.

The receipt counts paid rows, single-unit simulations, physically evaluated dictionary steps, attempted search operations and the individual counters. Static columns need one current-mask step per word and store uses all four. Work sums tested plain profiles, candidate expansions, indexed pairs, residual atom scans, attempted pair trials including a stop check, visited index chain entries and replacement scans. It is a search counter. Gram construction, sorting, linear solves, allocation and moment evaluation take additional CPU. The integrated runner measures time separately.

Use a C++17 compiler, NumPy and one BLAS thread. From the evidence directory run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p aggregate/.cache
export AGGREGATE_SPARSE_LIB="$PWD/aggregate/.cache/libaggregate.so"
g++ -std=c++17 -O3 -march=native -shared -fPIC aggregate/sparse.cpp -o "$AGGREGATE_SPARSE_LIB"
python -B -m unittest aggregate.test_sparse
```

The five [tests](test_sparse.py) use separate hand-seeded fixtures. They check acquisition coding, legal supports, paid errors, a small exhaustive support comparison, all 1,320 isolating observations, and dynamic counts for the analytic pair moments. The search was developed on separate smoke fixtures. No reference panel was used.
