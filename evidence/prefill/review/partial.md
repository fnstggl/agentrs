# Open conventional reader assignments

Run from evidence with the original prior library and the additional
reader-wise search library.

```sh
d="$(mktemp -d)"
export PREFILL_PRIOR_LIB="$d/libprior.so" PREFILL_PARTIAL_LIB="$d/libpartial.so"
g++ -std=c++17 -O3 -march=native -fPIC -shared prefill/review/prior.cpp -o "$PREFILL_PRIOR_LIB"
g++ -std=c++17 -O3 -march=native -fPIC -shared prefill/review/partial.cpp -o "$PREFILL_PARTIAL_LIB"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v prefill.review.test_partial
```

`partial.fit(x,y,scale=1)` returns a single program and a receipt.
The program contains a common shift, 21 law indices (zero for Last
and one for Total) and 21 writer masks in reader order. Bit i denotes
writer i. A mask of zero supplies the empty default. Explicit writes
can reach multiple cells. The representation admits independent choices
for different readers.

## Evidence and decision

The implementation calls the existing [conditional sampler](prior.md)
on the two commissioning inquiries and subsequent diagnostic probes.
The same author supplied that sampler. This comparator uses its
conditional representatives, weights and control calculation directly.
The receipt preserves the work and status of the source and the digest
of its full receipt for replay. The shift control and pointwise dominant
installed rule carry over. The fallback flag denotes failure to obtain
a consistent posterior representative.

The native table extends the 49-state goal integration from `prior.cpp`
to all candidate writer-set sizes 0 through 21. A posterior reader
can have at most 15 writers because six other nonempty slots remain.
For a fixed final reader and two law choices, agreement depends on
candidate size a, posterior writer-set size b and their overlap c.
A random entry hits both, only one or neither in proportions c, a−c,
b−c and 21−a−b+c divided by 21. Integrate the same rating over all
seven values for both cells, starting from zero. Compare the two
contents after 5, 7, 9 and 10 submissions with equal weight. Compare
their halved integer values when the final reader uses floor mean.
The remaining diagnostic operations are injective on the default.

The objective averages over the posterior sample and the 21 possible
readers. Each deployed question ends with a single reader, so
independent reader-wise optimization maximizes this finite objective
for a fixed orientation. This calculation uses the stated distribution
of goal inputs, with no drawn assessment logs.

## Bounds

Seed with the posterior writer sets, their opposite laws and the empty
set. For each law and cardinality, a branch has a forced set F and a
free set U with k further writers to choose. For a posterior writer set B,
the minimum overlap is |F ∩ B| + max(0, k − |U ∖ B|), the maximum is
|F ∩ B| + min(k, |U ∩ B|). Take the secant slope m of the agreement
function h between these bounds. Set its intercept to the largest
h(c) − mc over every integer c in the range. This gives an affine
upper bound without a curvature assumption.

Summing the bounds over the sample gives one constant plus an
additive gain for every unresolved writer. Taking the top k gains
maximizes this bound and gives a concrete candidate to score exactly
against the sample. Forcing the opposite choice of one writer costs
at least the difference in gain to the relevant selection cutoff.
Fix any such writer whose alternative cannot improve the incumbent.
Otherwise branch on a writer involved in large bound slack. Explore
largest upper bounds first, at most 1,024 × scale nodes per reader.
The receipt includes work, attained values and remaining bound gaps.
The comparison tolerance is 2 × 10⁻¹² in floating point. This is a
numerical search guarantee without interval arithmetic.

The score head is refitted over all paid observations. In case the
preferred orientation changes, each reader may use its open decision
or its best compatible posterior representative. A dynamic program
maximizes agreement among those alternatives by total signed error
margin. The two openings supply eight points of initial margin. A
reversed head requires strictly positive margin and an unreversed
one permits a tie. Any repaired readers are recorded in `replaced`.

`search_complete` describes the conditional open search before sign
repair or an analytically resolved control. It does not certify global
optimality after a repair. `source.complete` describes enumeration
of the underlying posterior. The empirical distribution and optimized
agreement can both carry sampling error. Scale four increases sampler
attempts and the search allowance fourfold while keeping the returned
bank limit at 128 representatives per structural mode. A candidate need
not have zero paid error. For example, the synthetic
`fixture(479562, 'total', 32, False)` at scale four gives total paid
error two. Other tests cover analytic endpoint probabilities, full
enumeration on reduced writer domains, exhaustion flags, zero writes,
a sign conflict and every shift.
