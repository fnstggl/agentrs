# Contact credit practice, separate readback

The reader uses the eight public practice receipts. It regenerates every order, law, response column and display offset in the published random stream, then calculates every reading using simultaneous pair comparisons. It uses no implementation imports from the runner. The only inputs to the proposal routine are the batch indices for its separate random stream, the issued words, the first sixteen displays and the local motion routine. The routine has no facility to read later labels. Under the four-command practice law, unused table entries 5–7 are random and untested.

For each of 80,800 installations the script screens 32 motion proposals using the opening offset. First maximum wins. It enumerates the no-edit and 30 one-edge programs, then checks the 32 sampled pairs drawn with replacement from 420 choices using distinct unordered mover pairs. A separate C++ function computes every contact from simultaneous proposed positions. A pause sets a flag only for an unheld mover. A cancel reverts its endpoints. Applying both cancels and pauses tests proposals before any reversion. Each candidate starts calibration from scratch over the paid prefix. The separate control swaps the eight eventual observed replies with the next row cyclically. In both conditions credit subtracts the no-edit agreement on that same outcome. The exchanged condition preserves the proposed graph and its own future words, so it is a control for outcome matching with potentially nonzero gains.

We reconstructed all 39 features, future forecasts, actual and exchanged improvements, and both cumulative regressions. Each update adds its design Gram matrix and two target cross-products. The unit ridge penalty applies to every coordinate, including the intercept. Scores use the joint prediction, exchanged prediction, sum of two individual predictions, or observed prefix gain. Compare to zero before the first surviving maximum at twelve decimals. Every hundred-installation validation sample is disjoint by generation stream and excluded from updates. Validation tapes are generated up front, so the held batch is accessible to the training process. The check establishes numerical reproducibility with that batch omitted from fitting. The records do not attest to process isolation or actual wall-clock order.

The replay rebuilds the chain of checkpoint bytes in memory, restoring sufficient statistics from serialized values after update 1 and update 10. Timing fields are copied from the receipt and combined arithmetically. No local parameter files are read or exported. Scripts use the same NumPy random family and binary64 matrix runtime as production to compare byte commitments. The fixture suite cross-checks all 451 actions against a scalar implementation, changes future words and outcomes independently and solves an augmented least-squares problem as a check on the ridge normal equations.

## Results

All 808 state and parameter snapshots, 800 update records, eight validation batches and 32 full validation decisions matched the archived digests and values. This covers 1,939,200 orders, 15,513,600 moves, 2,585,600 initial table proposals and 40,723,200 future display forecasts. The archived training sum is 83.79 CPU seconds. The separate full readback used 84.13 CPU seconds on Python 3.12.14 and NumPy 2.5.4. Neither clock sum includes compilation of the review kernel. The training bills come from measured setup and chunk calls and omit outer checkpoint and archive I/O.

Out of 2,560,000 sampled training pairs, 255,084 had positive relative accuracy, 250,271 negative and the rest zero. Only 33,283 (1.30%) had gains unequal to the sum of the two single changes. Only 3,626 (0.14%) were positive while neither single gain was positive. Pair draws with replacement create repeated examples. Nonadditivity here includes effects of separate display refits and discretized accuracy.

At the last checkpoint, relative to no edit over 6,400 validation readings, the joint rule gained 47 correct predictions. The single-effect sum gained 37, the exchange control 20 and the paid-only rule 27. The joint rule beat the single sum in five of eight histories. Hindsight selection on the same offered pairs with fallback could gain 736. The joint validation gain across 0, 100, 1,000 and 10,000 installations was 0, 36, 17 and 47 hits, respectively. These are descriptive practice results with repeated validation and small effect differences. The joint advantage cannot be attributed solely to contact interactions. This readback covers no deployment grades.

## Reproduce

From the evidence root use a little-endian 64-bit runtime with one numerical thread. Exact bytes can depend on the NumPy and BLAS build.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CAROUSEL_MOTION="$(mktemp -d)/practice_motion.so"
g++ -O3 -std=c++17 -fPIC -shared carousel/review/practice_motion.cpp -o "$CAROUSEL_MOTION"
python -B -m unittest carousel.review.test_practice_read
python -B -m carousel.review.practice_read "$CAROUSEL_MOTION" | cmp - carousel/review/practice_read.json
```
