# Smaller-form practice and training audit

From evidence run the following on the original local records. The
training check needs the local weight-only files and optimizer states.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m prefill.review.lesson_check prefill/.cache/lessons
python -m prefill.review.learn_check prefill/.cache
python -m unittest -v prefill.review.test_learn_check
```

The review modules use no production imports. They share the stated
seeds and standard random-number implementations. The simulation
reconstructs public replies independently using seven arithmetic
operations and an array of stored totals. Only the simulation receives
its target assignments. All model inputs come from purchased prefixes.
Indices into the later probe grid are used for evaluating the loss.

## Observation and commitments

The reader regenerated all smaller-form schedules and assignments,
including the coverage requirement and balanced read multiplicities.
For each distinct writer in a measurement it enumerates link patterns
with integer weights (slots − 1) raised to the number of misses. It
compares forecasts computed from the resulting independent-link
likelihood ratios to the original floating values and verifies hashes
using the archived precision. This checks logical reconstruction of the
pre-reply records. Whole batches are archived after purchase, which
cannot independently certify the timing of each commitment.

All 10,000 histories, 320,000 replies, 160,000 Cartesian outcomes,
charges and commitments matched. The largest forecast discrepancy
was 1.12 × 10⁻¹⁶ or less. Among the grid probes, 135,032 addressed a
writer-reader pair that had never appeared together on that prefix.
Those probes included 34,820 of the 41,813 positive links. No recorded
practice inquiry after commissioning used more than two writes.

## Directed anchors

A visible link supplies three ordered comparisons along each axis.
When two entries both fired, both directions count. For a row with
k hits the numerator adds k(k−1) and the denominator adds 3k.
Transpose the grid for writer comparisons. Empty grids contribute
no conditional terms and still supply ordinary effect labels.

| Slots | Forms | Directed terms per axis | Same readers | Same writers |
|---:|---:|---:|---:|---:|
| 3 | 3,340 | 53,418 | 13,340 | 17,246 |
| 4 | 3,340 | 40,044 | 7,218 | 9,604 |
| 5 | 3,320 | 31,977 | 4,542 | 5,994 |

These descriptive rates pool terms across investigations. Training
normalizes within each block. Directional anchoring recovers the
prior match probabilities in expectation under random sampling.
For s slots the reader prior is 2/(3s−1). For writers let U(m,s)
count surjections from m keys to s slots by inclusion-exclusion.
Equating two writers contracts the keys, giving exact match prior
U(3s−1,s)/U(3s,s). This gives 0.31934, 0.23835 and 0.19014 at the
three sizes, below the 1/s reference used in the writer logits.

## Training reconstruction

The replay keeps the eight-entry floating reduction order using
independently enumerated outcomes. It verifies the source commitments,
block order, signed outcome decoding, feature bytes, probe indices and
targets. The shifted control exchanges the two halves of each 20-form
batch. Weight initialization follows the declared order and seed.
The checker reconstructs the network in functional form, computes
gradients by PyTorch autograd and applies norm clipping and the Adam
moment equations directly. It compares all reported optimizer losses,
gradient norms and parameter hashes, archived checkpoint tensors,
final parameters and both Adam moments. A shared live replay checks
both the resumed and the uninterrupted histories.

At selected updates, a second implementation uses matrix products,
explicit summation over positive anchors and the three possible
neighbors, and log-sigmoid losses. It compares loss and gradients
for every learned tensor in double precision. The reader shares
PyTorch and CPU kernels with training. It does not assess elapsed
charges, undeclared external information, proposal sampling or
development generalization. The reviewer authored the separate
conventional posterior solver, which is unused here.

The 2,000 independently recomputed updates matched all 2,500 ledger
entries, 20 saved checkpoints and five final optimizer states. No
gradient norm exceeded two. The separate double-precision comparisons
at updates 1, 5, 50, 100 and 500 across four modes differed by at most
4.45 × 10⁻¹⁶ in loss and 1.12 × 10⁻¹⁶ in any parameter gradient. Three
tests cover orientation reversals, agreement of the two feature
calculations, falsified histories with recomputed hashes, the blind
and individual information masks, and empty conditional supervision.
