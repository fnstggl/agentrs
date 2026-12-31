# Independent acquisition check

Use the same Python environment and worker limits as held_check.md.
This check reads only tapes and the practice weights, with no D01 grade
or goal data. Its numerical kernels are independent of belief.cpp and
acquire.py.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p work/.cache/resolver
export VERIFY_CROSS_LIB="$PWD/work/.cache/resolver/cross_check.so"
g++ -O3 -std=c++17 -fPIC -shared resolver/review/cross_check.cpp -o "$VERIFY_CROSS_LIB"
python -m unittest resolver.review.test_acquire_check
python -m resolver.review.acquire_check --all
```

The optional faster invocation without --all checks every event against
its logged scores, and computes utilities independently for all decisions
in the first group plus prefix lengths 1, 7, 15, 16, 24 and 31 in every
other group.

Use the mismatch identity from held_check.md. For each distinct ordered
pair of route positions A,B, fix their bindings to i,j and sum exact
likelihood numerators over a third position C. Identical bindings and
identical mismatch patterns are allowed. Let Lij be this joint mass
including the paid history and Li its row sum. Two independent probes
use the very same route position with probability one third. Otherwise
they use distinct positions. The unnormalized second moment of the
binding frequencies is therefore

    Mij = (1[i=j] Li + 2 Lij) / 3.

Combine each clause's matrix and the diagonal single-route likelihoods
using the relevant prior, then normalize. The row sums give the next
route probabilities m. For menu responses U and public synthetic
responses F, contract U (M − m mᵀ) Fᵀ. The reduction in mean squared
prediction error for a single response is the average of these squared
covariances divided by the predictive variance, using zero for variance
at or below 1e−14 as in the implementation. Reversing both displays
leaves the utility unchanged. Compare all three rankings on each paid
prefix. Ties use twelve-decimal scores and earlier menu position.
Cross-prior disagreement counts compare menu positions on the same
prefix. They are local alternatives before the next reply. They do not
measure the downstream effects of executing a different buyer.

Every raw response is treated as supplied. No attempt is made to certify
historical event timing, isolation or random choice of routes. Replay
checks the absence of a need for future feedback in the recorded
decisions. Work counters cover the specified terms, triples and menu
scores and leave linear algebra and sorting to the recorded clocks.
Comparison of this fixed 128-word public design criterion does not prove
optimality for the population or a performance improvement.
