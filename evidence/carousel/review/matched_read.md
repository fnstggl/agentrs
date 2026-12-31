# Compatible-anchor training replay

This readback takes the eight public practice files and eight matched
receipts as inputs. It accesses no stored coefficients, training
implementation or deployment grades. The original words and replies are
treated as paid observations. Their source generation has a [separate
readback](practice_read.md).

## Support and replay

For a fixed law, a pulse after reset uses only the column of its single
nonzero command. The two openings fix the display. Each observation
therefore restricts exactly one column. Independent uniform columns give
each compatible law-and-table combination the same prior probability,
so the conditional law mass is the product of four surviving column
counts. The unused response columns contribute a constant factor and
stay at their original screened values.

The checker writes each column number in base three, most significant
digit first, and subtracts one from each digit. This gives lexicographic
order. It simulates simultaneous proposals, coincidences, cancellations
and one-tick holds for each nonempty five-tick mask, including zero ticks.
For each sensor and reading it stores one 729-bit set per law. Intersecting
these sets gives the exact supports. Each mass is at most 729^4 and the
sum is less than 2^40. The first of five replayed random variates picks a
law by cumulative mass with equality advancing. For each command the
checker counts set bits and uses binary search for the corresponding
ordered bit. It verifies the support counts, masses, random draws, chosen
indices, changed table count and full anchor digests including the three
unused columns. Sampling uses the specified binary64 variates.

For every original batch the checker independently computes the 32
direct screening predictions using command counts and sums of
displacements. It verifies the original anchor and entire edit list
before replacing any columns. The checker reuses the independent
`practice_motion.cpp` contact simulator and `practice_read.py` helpers
for pair enumeration, features, rewards, ridge fits and assessment. It
reconstructs the shifted and ordinary targets only after committing the
forecast. Checks include unchanged even batches and validation inputs,
statistics and parameter digests, all validation choices and errors,
every checkpoint chain in memory, and the recorded cost arithmetic.
No coefficients leave the process. Reproduction of committed numbers
cannot establish the original process order, privacy boundaries or clock
readings. The buyer pays no new orders for this reuse. The original
collected tapes and their costs remain part of the underlying work.

## Findings

All eight histories matched, including 808 cumulative states, 32
validation assessments, 2,585,600 screening proposals and 40,723,200
later displayed predictions. Every one of the 40,000 odd-batch anchors
changed. All three laws remained possible on 18,446 prefixes, one law on
10,263. No prefix fixed both the law and all four columns. The sample
included 13,224 Direct, 13,486 Yield and 13,290 Dwell laws.

Compatibility applies to the sampled columns together with the sampled
law. Once unconnected, the table itself matched all sixteen observations
after refitting on only 14,451 pulse rows. It matched all eight later
readings on 54 rows. Of 1,280,000 pulse pair draws, 18,470 gains differed
from the sum of their single gains and 1,829 gained with neither single
positive. These counts include the effect of separate display refits
and repeated pair draws.

Validation uses an even batch and retains the original screen. Over the
6,400 later readings the joint rule gained 0, 36, 43 and 46 correct
predictions over the unconnected table at the four successive snapshots.
At the final snapshot the marginal rule gained 47, exchange 36 and the
paid-only rule 27. Hindsight selection over these offers could gain 736.
The same validation rows recur across snapshots. This result does not
test deployment on new seven-command installations.

The recorded retraining charges sum to 31.253 CPU seconds. The full
replay used 44.806 user plus 0.386 system seconds on one CPU thread,
excluding compilation and unit tests. These measurements cover different
work. Archived costs omit outer checkpoint and archive I/O.

## Reproduce

Use the original little-endian NumPy and BLAS environment from the
evidence root. Three tests include exhaustive scalar simulation of all
choices for one command, absent columns, exact mass ties, an impossible
branch and rejecting future evidence.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
scratch=$(mktemp -d)
g++ -std=c++17 -O3 -shared -fPIC carousel/review/practice_motion.cpp -o "$scratch/practice_motion.so"
python -B -m unittest carousel.review.test_matched_read
python -B -m carousel.review.matched_read "$scratch/practice_motion.so" | cmp - carousel/review/matched_read.json
```
