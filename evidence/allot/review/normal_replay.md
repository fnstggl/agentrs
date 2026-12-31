# Paid input and optimizer audit

Independent reconstruction for the first normal estimator. The reviewer
developed the earlier conventional structured buyer. Neither that buyer
nor the production simulator, feature extractor, recurrence executor,
network or training loop is imported. The first script regenerates exactly
the announced practice records and checks their public commitments. The
second trains from those verified inputs. No evaluation data, additional
purchases, deployment claims or binary artifacts enter this review.

From evidence with matching Python, NumPy and CPU PyTorch versions, run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest allot.review.test_normal_replay
python -m allot.review.normal_inputs allot > /tmp/normal_inputs.json
cmp /tmp/normal_inputs.json allot/review/normal_inputs.json
python -m allot.review.normal_replay allot > /tmp/normal_replay.json
cmp /tmp/normal_replay.json allot/review/normal_replay.json
```

An optional second argument `work/.cache/allot` adds byte checks against
the stored practice and feature records. The training reader will also
compare all local epoch tensors using the weights-only loader. Public
replay uses committed hashes instead. The two scripts each reconstruct
the inputs. Compressed byte identities require matching serialization
libraries. Reduction order matters even for equivalent matrix products.

## Input and information boundary

All 105 practice blocks and 21 compressed feature blocks matched exactly.
The 10,500 episodes contain 336,000 paid readings, 336,000 resets and
3,967,219 actions. Every tenth encounter is a catalog investigation.
The three nominal practice sizes therefore give 90, 900 and 9,000
normal-estimation examples. Of 500 extra encounters, 450 supply 3,600
validation labels. Both sides of every binding example have two through
six active axes. Rule search itself is outside this audit. The recorded
two learned equations coincide across sizes. All 224 padded truth-table
cases agree with direct reasoning about weighted sums and first failures.

Each example uses the first 24 prices for calibration and 23 nonempty
probes for evidence. The reader rebuilds the rate grid and likelihoods
from observed values, then applies the higher-scoring equation. The
withheld eight questions determine their own feature vectors. Only their
observed displays determine their target labels given the empty meter.
Reconstructed hidden match counts are used separately for audit.
One of 216,000 training price-grid cells disagrees with the generating
count. None of the 10,800 held cells does. The selected equation agrees
with the generator in 8,649 training cases and 437 held cases. All 13
held disagreements assign Queue to Flexible. The density approximation
and the special case for generic irregular schedules are distinct.
No generic fallback is exercised by these practice batches.

All 75,600 target labels agree with their generated compatibility bits.
A withheld pair is also present among the support comparisons 80 times
in training and eight times in validation. Repeated pairs remain charged
and included. The singleton opening fills three slots with the same code,
255. Its likelihood is uniform along the two unused dimensions. They can
still receive learned messages. As a post hoc check only, zeroing their
design vectors at inference with the final trained weights changed 16
held decisions and gave 3,212 hits in place of 3,210. No fit or recorded
comparison was replaced.

## Learning replay

All nine fits start independently at seed 280284. The one-step version
executes the recurrence once and trains on that prediction. The other two
train on all four predictions. The rotated condition moves complete
eight-answer vectors cyclically by one training episode and preserves
the input comparisons and target questions. Validation always uses the
unrotated held set. No example outside each eligible prefix enters its
updates. Accessible examples and update counts rise together.

The functional reader uses PyTorch's GRU cell kernel, automatic
differentiation and matrix products. It implements clipping and Adam
updates separately and runs without restarting at epoch boundaries.
The direction sum groups the three comparison slots before the 23
purchases to match the floating-point reduction in the original einsum.
A purchase-major flattening initially changed some first-update weights
by up to 1.49e−8 despite identical loss. The separate NumPy test computes
reset, update and proposal gates explicitly in float64 on 18 paid examples.
One-step and four-step predictions, losses and six directional finite
differences passed, along with prefix isolation and rotation checks.

The uninterrupted runs matched 72 epoch permutations, 2,664 losses and
post-update parameter digests, every held prediction metric, and all
local model and optimizer tensors at each epoch. The maximum pre-clipping
norm was 0.632 or less. No clipping occurred. Correct held predictions
at the final step of each condition follow.

| Practice size | Trained | One step | Rotated labels |
|---|---:|---:|---:|
| 100 | 3,043 | 2,894 | 3,032 |
| 1,000 | 3,177 | 2,885 | 1,379 |
| 10,000 | 3,210 | 2,889 | 2,328 |

The fixed vote scores 2,898 of 3,600. The untrained recurrence scores
2,807 at step four and 2,955 at step two. These counts concern reserved
homogeneous pair probes within one practice history. The audit provides
no inference about compound assignments, actual inquiry or retention.

Reported CPU intervals total 16.77 seconds for purchases, 9.27 for input
processing and 90.47 for optimizer epochs. The epoch files total 2,065,920
bytes. The independent local checks used about 13.30 CPU seconds for the
inputs and 79.19 for training and validation, excluding tests, wrapper
checks and the padding sensitivity diagnostic. These figures cannot
authenticate elapsed time or the historical restart sequence.
