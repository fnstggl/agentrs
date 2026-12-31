# Format negotiation under latent routing

[Decision](decision.md) · [First trial](first.md) · [Specification](plan.md)
· [Acquisition](acquire.md) · [Weighted projection](distill.md)
· [Follow-through](diagnostics.md) · [Service](service.md)

These are D09 development observations. Run from the evidence
directory with Python 3.12, NumPy 2.5.4 and g++ 14. Native arithmetic
uses 128-bit integer extensions. Exact binary logs also depend on
library reduction order. Use a private build directory.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p work/.cache/resolver
for stem in count grammar product belief
do
    g++ -std=c++17 -O3 -shared -fPIC "resolver/$stem.cpp" -o "work/.cache/resolver/$stem.so"
done
export RESOLVER_CHALLENGE_LIB="$PWD/work/.cache/resolver/libresolver_challenge.so"
g++ -std=c++17 -O3 -shared -fPIC resolver/challenge.cpp -o "$RESOLVER_CHALLENGE_LIB"
python -m resolver.result
python -m resolver.weighted
python -m resolver.cache
python -m resolver.diagnose
```

The original four buyer histories are included in full. For earned,
neutral and scrambled, the three compact receipts preserve every
purchased word and reply, every chosen and runner-up index, predicted
probabilities and scores for those positions, prefix commitments,
clocks, bills and cryptographic digests of every full candidate vector.
Regenerate their complete numerical histories from these purchases
without a simulator call. This creates three untracked local archives
and requires several minutes on one CPU. The script requires byte
equality, including all reconstructed proposals. It preserves the
original clocks. Use a clean scratch copy when generating outputs.

```sh
python -m resolver.pack expand
python -m resolver.buyers combined
python -m resolver.buyers details
```

See [original checks](review/review_pilot.md), [practice](review/practice_check.md),
[ordered beliefs](review/held_check.md), [deployment](review/review_terms.md),
[acquisition moments](review/acquire_check.md), [seven buyers](review/review_acquisition.md),
[optimization](review/distill_check.md), [rounding and deployment](review/review_weighted.md),
[service](review/review_service.md), and [population analysis](review/floor.md).
Each gives its own commands, setup, independence and limits. Diagnostic
calculations never determine a proposal or determine gate status.

Acquisition, fitting, training and grading write once and preserve
measured times. They intentionally reject overwriting a receipt with
a new timing. For new measurements keep public records intact and use
an isolated copy with new destinations. The release includes code,
compact measurements and independent readers. Build products, worker
state and temporary checkpoints are local only.
