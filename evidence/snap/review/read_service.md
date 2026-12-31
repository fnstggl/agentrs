# Service on the Rival stream

Use the same Python and numerical environment and the four practice
moments per group as in [the score audit](read_criteria.md). From
the evidence root run

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
tmp=$(mktemp -d)
export SNAP_TRAJECTORY_READ="$tmp/reader.so"
c++ -O3 -std=c++17 -fPIC -shared snap/review/read_trajectory.cpp -o "$SNAP_TRAJECTORY_READ"
python -B -m unittest snap.review.test_read_service
python -B -m snap.review.read_service | cmp - snap/review/read_service.json
```

The checker regenerates the 160 ordinary proposal banks from the paid
prefixes and reconstructs every cold Consensus decision. For protected
cold calls it matches the actual Fresh body, checking both endpoints
against the earlier Project audit. At 20 and 24 the Fresh geometry is
taken as supplied after checking its divider and credit against the
ordinary decision.

Every request starts with the previously reconstructed byte string,
or an empty one. The verifier appends the disjoint batch's unsigned
error counts, matches the full paid errors and derives the current
polarity. A candidate qualifies up to and including nine percent
error after orientation. For a Retained hit the verifier rebuilds
the full vote matrix, features and paired-model utility digest,
including candidates over threshold in the votes. Only eligible
candidates may be selected. The test compares the selected index,
the prior and resulting state hashes, byte counts, and program.
Reserializing does not move a reused winner to the front of the bank.

All 1,000 deployments, raw features, refits, goal grades and ledger
sums match. There were no head ties or cap misses. The maximum CPU
charge for one release and its head was .371 seconds rounded up,
and the reported peak was 65,956 KiB. The cumulative fit costs exclude
the common acquisition. Adding it once per full trajectory leaves
the maximum below 1.93 CPU seconds. The figures are reported clocks.
They do not certify actual runtime, process isolation, or that no
other memory was retained. The state lengths cover only the explicitly
serialized bytes, excluding the trained scorer and fixed code.

| Method | Reuses | Rebuilds | Max bytes | CPU over 40 streams | With buyer |
|---|---:|---:|---:|---:|---:|
| Fresh | 0 | 0 | 0 | 8.43265 | 39.87863 |
| Retained | 100 | 20 | 3706 | 5.04320 | 36.48918 |
| Cache | 86 | 34 | 157 | 5.69976 | 37.14574 |
| Increment | 100 | 20 | 3706 | 4.31541 | 35.76139 |
| Ordinary | 0 | 0 | 0 | 6.32124 | 37.76722 |
| Fast | 94 | 26 | 156 | 3.64364 | 35.08962 |
| Final | 0 | 0 | 0 | 2.91030 | 34.35628 |

Rebuilds count only regenerations after a cache miss. Final serves
one request per stream. The remaining methods serve four. Retained
and Increment had identical serialized memory after each request.
Each picked outside the first position 23 times. Their selections
differed nine times, all at 20 or 24, with three gains, six losses
and a net 49 additional correct bits for Retained. At 32 they made
identical releases. The receipt lists those differences by group,
law, request size, two indices and signed hit difference.

Retained saves 40.19 percent against Fresh in the recorded fit costs
and 8.50 percent including the buyer. Its fit cost exceeds Increment
by 16.87 percent and Fast by 38.41 percent. Capture at 16 trails Fast
by .02551, already at the initial release before any hit. These
measurements do not support the required saving and quality tolerance.
The four requests and five laws share eight groups.
