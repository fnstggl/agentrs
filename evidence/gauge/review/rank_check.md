# Checking the dependency selector

From the evidence root, the reader expects the regenerated NumPy archives
in `work/.cache/gauge/returns` and `ranking` and the eight frozen
`prior/live-*/10000.npz` files with their digest sidecars. It reads
the three corresponding public histories `returns.json.gz`,
`ranking.json.gz` and `training-live.json.gz`. To reproduce those
local inputs, run the original live training and the per-group
`gauge.returns` and `gauge.rank` jobs in order in a separate working
copy. No production modules are imported by the reader.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest gauge.review.test_rank_check
python -B -m gauge.review.rank_check | cmp - gauge/review/rank_check.json
```

## What is checked

Regenerate orders and analog replies using the independent group and
block seeds. The visible schedule always uses its original connector
numbers. For the internally redirected fifths of each batch, all nine
gain columns are instead set to .81. On each first 16 orders, rebuild
the 18-slot statistics, two attention passes and explicit GRU arithmetic
from the frozen prior tensors. Compare all proposed signed integer
coefficients to the block. This tests the inference boundary without
repeating optimization of the prior.

Enumerate the 72 edits in registered product order, store a dictionary
of first occurrences of the complete integer tensors and compare that
mask. Simulate each candidate by an input-indexed integer affine update
and a logistic expression for the quantized activation. Independently
calibrate by joint state/response counts at 16 and 24. Score all 64
held replies under each resulting head. Only first-16 responses
contribute to descriptors. Every array and block identity is checked.
The recorded per-block unmasked argmin is safe here because duplicated
weights have identical losses and the first occurrence is always
retained. This reasoning does not remove duplicates by behavior.

Rebuild the 67 features and train-only scaler. The first 20 blocks
per group enter the fit and the final two enter held validation.
The scaler pools retained candidates across training tasks, while
the objective gives each task equal weight by dividing by the number
retained. Rotate only the retained targets within each task for
Misplaced. Recreate all three initial networks, all 160 parameter
updates per fit, the loss and gradient norm at each step, final
parameter bytes, validation forecast hashes and the first valid
maximum on every held example. This part uses the same PyTorch CPU
arithmetic, Adam and gradient-clipping kernels. It uses the archived
training arrays after independent numerical checks to retain their
original last bits.

## Findings

All 176 blocks, 3,840 optimizer steps and 24 final selectors matched.
The 17,600 monitors cost 563,200 orders or 5,632,000 actions including
held exposure. Of 1,267,200 proposals, 158,562 were duplicate weights.
Nine cases retained 45 variants. All remaining cases retained 63.
No held outcome influenced the first-16 bank or descriptors.

Alternative histogram ordering changed the two Brier losses by at most
6.89 × 10⁻¹⁵ and changed no per-device minimum. A slope exactly equal
to zero still matters for directional descriptors. Among alternatives
with absolute fitted slope below 10⁻¹², integer likelihood products
identified 26 exact zeros, all retained. Eighteen had tiny negative
slopes using the original floating reduction. Regrouping terms in the
joint histogram reversed five sign choices in training and none in
validation. The reader replays the original separate lit and unlit
sums to restore the orientation. Every recorded float32 descriptor then
matches. The receipt field `features` counts differing entries.

On 1,600 held devices, average two-calibration Brier loss was .217776
unchanged, .215100 with Both, .215136 with Early and .221011 with
Misplaced. Both and Early chose different programs 186 times. Both had
lower error 89 times and higher error 97 times. The mean difference
favored Both in four of eight groups. The two-horizon commitment
therefore has little isolated support here. Without the mask, a
duplicate would win on 8, 6 and 977 validation devices respectively.
Misplaced rotates labels in a fixed edit order and preserves strong
dependencies between neighboring labels.

## Interpretation and limits

The two loss targets share the same last eight words. Their difference
comes from recalibration, with graph and exposures held fixed. The
per-block floor can pick a different candidate under each calibration.
The held selector ceiling takes a single candidate minimizing the
average loss across both. Both are examiner diagnostics on noisy
outcomes. Neither estimates the deployment-quality ceiling. The
one-horizon selector is trained on the first loss and assessed against
the same two-loss validation objective as the other arms.

All costs refer to the saved run. The reader verifies purchase counts
and checks nonnegative finite resource fields, retaining independently
regenerated timing differences. The original ranking jobs exceed 524,288 KiB for groups
1–3 and 5–7, already during array assembly. Peak reported usage is
553,996 KiB. Groups 0 and 4 stay below the threshold. The per-process
high-water mark is shared across multiple jobs, so these measurements
do not isolate an individual allocator or show memory usage of a
deployment fit. Preserve this overrun when applying the pilot envelope.
The return batches peak at 379,336 KiB. The timing summary counts
each distinct base-loader measurement once and uses archived costs. This check does not
establish process isolation, actual elapsed time or transfer to any
other population.
