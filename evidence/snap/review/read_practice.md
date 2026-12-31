# Training and exposure readback

Use the evidence root, the original NumPy runtime, one numerical thread and standard Python assertions. The only producer function called is the supplied C++ `locate` proposal search. This is a complete reconstruction conditional on that candidate generator. Regeneration takes several minutes on one core.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
build=$(mktemp -d)
export SNAP_REPLAY_LIB="$build/locate.so"
g++ -std=c++17 -Wall -Wextra -O3 -march=native -fPIC -shared snap/locate.cpp -o "$SNAP_REPLAY_LIB"
python -B -m unittest snap.review.test_credit_replay
python -B -m snap.review.credit_report
```

The receipt includes varying CPU seconds. Exact byte comparisons also depend on floating-point contraction and library versions. The replay reconstructs states transiently to check the parent hashes. No weights or optimizer states are exported.

## Exposure

I independently generated the layouts, display reversals, bits, noise, ordering and assessment permutations from the specified seeds. Integer ranking by adjusted squared distance and then site ID recovers each focus path. The first position resets focus to home. Noise affects display only. Both prefix and later replies must match the packed bytes, including for validation. The reader checks the pre-reply seal separately, including work, geometry and forecast commitments. Its independent proposal inputs use the first 16 orders and their replies plus future positions. The new bits appear only in feedback and validation. Perturbing those bits leaves proposal, forecast and feature hashes unchanged.

Across eight histories there are 80,000 training and 800 distinct validation installations. At 32 orders each the total is 2,585,600 orders, 10,342,400 replies and 36,198,400 primitive moves. Validation accounts for 25,600 orders. Validation data are scored only at initialization and after 100, 1,000 and 10,000 training tasks per history. Each history has separate validation seeds. The validation episodes are reused across checkpoints, so their results are paired.

The training **devices** are dividers or have two through six handles and credit 0, 4 or 9. Even here the supplied **candidates** include eight-handle geometries and credit 16. The evidence tests transfer of selection to new observation sources. It supplies the large-device operations to the estimator during practice.

## Reconstruction

For each endpoint returned by the native search the reader rechecks legal geometry, focus, paid mismatches and optimal four-positive color loss under either sign. It enumerates all 15 dividers and verifies the selected one, then reconstructs lexicographic deduplication, paid sign, temperatures, indicator forecasts and six profile arrays. The 110 features are computed again from distances, lagged positions, weighted predictions, local smoothing and interactions.

Let d be +1 or −1 according to the first eight displayed bits. For displayed response y the target is t = d(2y−1). Let v be the linear score in this orientation and let z be a proposed displayed bit. Its predicted correctness is (1 + d(2z−1)v)/2. The difference between two such predictions minus their measured difference is d(z−z′)(v−t). Independent draws from the proposed mass put probability 2p(1−p) on disagreement, where p is the predicted positive mass. The expected squared error of the difference is therefore 2p(1−p)(v−t)². For an individual candidate, four times squared correctness error is (v−t)². Permuted targets retain the paired weights. The fitted objective is linear before prediction clipping.

In addition to byte-level replay, tests explicitly sum over ordered pairs on eight examples and compare value, centered finite differences and ridge stationarity for all three updates. The paired and unit-weight normal equations use the same BLAS multiplication order as the measured fit. Ridge strength is .0002 times total weight, with the unit lower bound. The reader also checks forecast isolation, changed labels, costs, seals and focus timing.

## Results and limits

Every one of the 808 batch receipts matched, including the 32 checkpoint validations and all training-state, parent and final commitments. The largest relative normal-equation residual was below 9.4e-15. The summed recorded training CPU cost including validation was 237.523 seconds. Maximum recorded process peak was 68,252 KiB. No measured history reported a resume. Full independent replay took 174.389 CPU seconds, excluding the native build, tests and final report formatting.

| Completed tasks per history | Paired | Unit weight | Permuted |
|---:|---:|---:|---:|
| 0 | .873281 | .873281 | .873281 |
| 100 | .888008 | .888418 | .804668 |
| 1,000 | .889023 | .889375 | .807598 |
| 10,000 | .889297 | .889023 | .810078 |

Of 5,120,000 later training ticks, 2,702,753 have weight above 1e-12. The shuffle changes 2,259,558 target bits. The final paired and unit-weight selectors choose different indices on 55 of 800 validation installations. Paired gains 14 correct ticks out of 51,200, wins five of eight history differences and loses three. These scores concern the smaller practice validation population. An advantage over shuffled or initialization alone cannot establish a benefit from weighting disputes over ordinary regression.

The proposal search is shared, including its placement attempts and selected trajectories. I verified the proposals it released and their fitted colors and forecasts, without independently regenerating all internal mutation paths. Code ordering and deterministic seals support the stated input boundary. They cannot authenticate historical clocks or prove the absence of separate side channels.
