# Independent single-path practice replay

The reader uses only NumPy and the recorded raw receipts. It regenerates
the signal settings, noisy displays, placement matrices, continuous
relaxation, all candidate edits and calibrated later returns. It also
implements the paired ranking objective and the two Adam updates per
20 installations. No producer module is imported.

All compared arrays, optimizer trajectories and commitments matched exactly.
The full replay of group 611300 and the primary 1,000-installation replay
of all eight groups needed no eigenvector sign adjustment. In total the
review checked 1,840 of the 8,000 optimizer steps in each mode. The
independent computation used about 327 CPU seconds on one thread.
The recorded training sections used 828.30 CPU seconds for data and
counterfactuals, 60.71 for True, 59.66 for Shift and 60.71 for Repeat.

## What is checked

* Rebuild every one of the 4,000 acquisition batches from the two
  independent generators. Check every tape digest, chronological link,
  100-installation checkpoint and public release digest. The paid bill
  for eight 10,000-installation histories is 2,560,000 orders including
  the repeated anchors, 46,080,000 moves and 20,480,000 scalar readings.
  The three training modes share the purchases.
* For the first 1,000 installations of every history, reproduce each
  proposal batch and all three optimization paths from initialization.
  Continue group 611300 through 10,000. For each of the other seven
  histories, resume the blocks ending at 5,000 and 10,000 from the saved
  state immediately before each block. Those isolated continuations test
  the update, without establishing the intervening gradients.
* This covers 920 batches of counterfactuals, 18,400 installations and
  7,893,600 calibrated proposals. Check all feature, training risk,
  future label and post-update weight digests at these batches, plus both
  Adam moments at every corresponding checkpoint. The other batches are
  covered by exposure replay, checkpoint links, public commitments and
  recorded costs. Their proposal and gradient calculations are unchecked.
* Check five stored first-100 rehearsal arrays in every group. Repeat
  cycles these same five blocks. Shift rotates the target rows within
  each batch by one while leaving candidate columns fixed. This preserves
  the overall distribution of targets at each placement and edit. It
  breaks assignment to the original device but leaves shared
  candidate-position information. True and Repeat see identical examples
  at the first 100 boundary.

## Credit and information

Each one-path fit tests 13 placements. Each placement contributes nine
rounded scales and 24 coordinate changes around its least-displaced
rounding, including any duplicate candidates. An eigenvector sign
reversal also permutes positive and negative coordinate edits. No device
identifier, true weights or true mode enters the proposal function. The
reader uses only the first 16 paid orders for the proposals, features,
gain and intercept. The remaining 16 orders supply the fixed
candidate's log of one plus normalized mean squared error. There is no
refitting on those orders. They are training outcomes.

Let p be the normalized mixture of 85% softmax weights on negative four
times relative prefix log risk and 15% uniform mass. With prediction
error e on one device, training minimizes the p-weighted squared
deviation of e from its p-weighted mean. This equals half the expected
squared difference under two independent p-draws. Its output derivative
is twice p times the centered error, averaged across devices. A constant
added to all later errors of one device changes neither objective nor
gradient. This trains relative ranking. It does not identify an absolute
future error level.

The tests explicitly sum the pairwise objective and check directional
derivatives. They also calibrate every candidate of three actual practice
devices by direct least squares, change labels after the fit boundary,
invert the display convention, reverse batch order and permute coordinates.
Permutation checks align a common sign and reorder edits consistently,
using 1e-7 relative and absolute tolerance. Coordinate diagnostics use
float64. All recorded digest comparisons require exact bytes.

## Reproduction

From the evidence directory, use the CPU NumPy environment with one
numerical thread. Regenerate the original training files first if absent.

    python -B -m intensity.train 0,1,2,3,4,5,6,7 10000
    python -B -m unittest intensity.review.test_training_read
    python -B -m intensity.review.training_read

The reader compares the regenerated non-timing contents with
practice.json.gz. It sums recorded CPU and wall times and takes the peak memory across
the measured sections separately. It cannot authenticate historical
clocks or execution isolation. It checks the training mechanism only.
