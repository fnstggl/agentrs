# Independent sample and retention reconstruction

Run from the evidence root with the buy and pool directories for all
five buyers and the lock and step ledgers for `cost-live`, `cost63-live`
and `cost63-shuffled`. No native sampling library is required.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest receiver.review.test_pool_check
python -B -m receiver.review.pool_check receiver/.cache
```

The checker reads each acquired prefix, verifies the stored input key
against source hashes, the acquisition key and the weights reconstructed
from the training ledgers. It checks the saved weights against a fresh
softmax of each selected parameter vector. It reuses the independent
[selection reader](selection_check.md) for the three-pair grammar,
signed prefix decoding, all legal approval and eligibility combinations
and conditioning work. It evaluates every drawn program on every paid
non-opening query, including repeat draws.

The reader implements the standard 64-bit Mersenne Twister stream in
Python. Each of the two sample sizes restarts its own fixed stream,
seed 19096350 or 19196350. It discards values below 2⁶⁴ modulo the
support size, then reduces accepted values modulo the support size.
This gives uniform integer ranks with replacement. The support uses
the native traversal order of mode, lexical order of eligibility masks
in 64-bit blocks, ascending approval IDs and ascending eligibility IDs.
Cumulative counts locate each rank. A third stream at 18896350 gives
the same 256 replacement contexts for all models.

For every model the checker packs eight separate 256-bit response
vectors. It uses Boolean combinations of guard truth tables and both
orders of the replacement pair to reconstruct all retry decisions.
For bit b at a given location with c ones across n positions the
sum of distances is c + b(n−2c). An integer contraction adds these
over locations. The result includes all duplicate positions. Each
self comparison contributes zero. Every sample array and integer
distance digest, seed and reported draw counter is checked.

The checker accumulates the weighted losses in feature order. Live,
two intermediate doses, displaced credit and the two fixed mixtures
use 256(n−1) as divisor. The older inclusive arm uses its original
weights and 256n. Large uses live weights on its independent 8,192
positions. The random control keeps draw order. Common counts samples
for each approval, including duplicates. Ties prefer the earlier
position. After sorting, take the earliest occurrence of each distinct
program, then the earliest representative of each distinct approval.
Concatenate the representatives with the remaining unique programs in
their original ranking order and keep at most eight. The plain ranking
omits the second grouping. Both must have the same first choice.

The [receipt](pool_check.json) records totals across repeated cases and
both deadlines. Coverage at 16 counts exact approval syntax after
selection, over 16 generators per law. It reports every arm for Seek
and live on the other buyers. The first-choice comparison with the
inclusive arm counts changes of winning index, with the same draw order.

The check covers the ten sampled or bypass arms only. It excludes the
separate exact benchmark, the training optimizer, acquisition policy,
deployed grades and execution telemetry. It uses the shared D01
compiler to compare the selected graph to the construction lock.
The rank digest checks the complete order. Only retained scalar costs
are stored for direct comparison. Sampling, signed support and Hamming
calculations are independent of the production sampler and ranker.
