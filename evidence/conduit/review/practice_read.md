# Reconstructing the moment learner's practice

The independent reader uses public generators, NumPy and the standard
library. It imports no training implementation. It places the one-tick
delay on the input masks of the affected earlier layers. A transition
table then propagates three-bit availability through a three- or four-layer
device. The tests compare this to a separate scalar frontier simulation.

For each group, reconstruct the silent and one-hot opening, complete the
first nine orders, and use only their replies to pick a positive adjacent
pair for the thinning treatment. Regenerate the remaining seven orders
and the 64 sampled ordered offers. Reconstruct current and previous
literals, density detrending, counterpart evidence and all 10, 17 and 30
input columns. Apply the true network from the preceding update before
generating the payoff words and match the archived prediction signature.
This is a check of chronology and feature sufficiency from reconstruction.
An archive alone cannot authenticate actual wall-clock ordering or
process isolation.

The reader packs each pair of successive frames into one integer for
factorial edits. It checks all four settings at fixed other bits and
directly sums signed products across 448 noninitial observations per
device. The future moments use all 32 crossed and all 32 independent
payoff orders. Only the first paid display bit fixes orientation. Forecasts
are of moments, not a list of predicted response bits.

## What the targets measure

At one noninitial tick the two frames have independent fair bits in
expectation. Random reversal of the levels separately for each factor
and each adjacent pair preserves the fair marginal even conditional on
the pair of positions chosen for that intervention. Within each quartet,
orders are dependent. Consequently the label estimates a signed coefficient
of the uniform-input response. It includes shared background and sampling
noise. Offer IDs are drawn separately from the positions changed in the
quartets.

At the second tick of each adjacent pair, hold the remaining bits fixed.
The evaluator-only contrast is the mean of the normalized signed reply
times the product of the two changed signs across the four settings.
Monotonicity permits only 0, +1/2 for AND, or −1/2 for OR. If either
time position is irrelevant under the actual split the contrast must be
zero. These checks use the generated device solely to assess consistency.
No split, path, agreement label or contrast statistic is input to training.
The receipt counts both offer occurrences that match at least one edited
pair and quartets that match at least one offer. Repeated offers can
produce different totals.

The empirical gains in the receipt are the signed change in squared error
against the zero predictor for each single-term forecast, in degree order
0, 1 and 2. For a scaled prediction b, observed target t, and degree scale
s equal to 1, √d or d, the change is (2bt−b²)/s². These summaries average
within each practice batch then across the stated chronological bands.
They do not establish the score of a selected graph.

## Replay scope

Recompute both Adam steps for each batch and mode. The shifted control
rotates all three target arrays by one example within each same-depth
batch, including the target indices associated with the source example's
own sampled offers. This preserves the depth mix and breaks the offer
alignment. The repeat control reuses the five first batches and their
targets while advancing the optimizer clock. Replies and purchases are
shared across controls. Only the true forecast has a separate pre-payoff
signature. The compact public archive allows checks of all data and
forecast digests, both steps' losses, every post-batch weight digest,
and the four public snapshot signatures. The optional local checkpoint
check adds all raw optimizer states, retained batches and predecessor
links. Cost totals use the historical records and cannot authenticate
the original clocks.

Run from the evidence directory with the documented numerical stack.

```sh
python -B -m unittest conduit.review.test_practice_read
python -B -m conduit.review.practice_read | cmp - conduit/review/practice_read.json
```

To also check locally regenerated snapshots add
`--checkpoints work/.cache/conduit/practice` to the reader invocation.
Exact numeric signatures require the same PCG64, floating-point and
linear-algebra behavior. The tests include a future-bit mutation, sign
normalization, a direct squared-error identity and finite-difference
gradients in all nine parameter arrays.

## Recorded observations

All eight histories agreed for all 4,000 batches, including 8,569,120
forecast values as committed by the batch hashes, 24,000 optimizer steps
in the three modes and the 800 local checkpoint records. Across 80,000
devices there were 6,400,000 paid orders and 51,200,000 replies.
The order charge is 166,400,000 moves.

* Of 5,120,000 pair offers, 197,704 (3.86%) matched a toggled unordered
  position pair at least once in the same device. In 8,119 devices no
  offer matched any toggled pair.
* Of 2,560,000 adjacent-pair factorials, 623,616 put both factors in the
  appropriate roles. Just 33,454 (1.31%) had a nonzero conditional
  contrast, 9,605 positive and 23,849 negative.
* Of 193,602 factorials matched by at least one offer, 671 positive
  and 1,916 negative contrasts remained. A match alone gives little
  assurance of a detectable conditional interaction.
* The average pre-payoff squared-error gain of individual pair predictions
  against zero was −0.00000775 for examples 1–100 per history, +0.00001559
  for 101–1,000 and +0.00002342 for 1,001–10,000. These small descriptive
  differences are from dependent practice observations. This diagnostic
  neither isolates the contribution of the crossed orders nor assesses
  deployment or new-group generalization.
