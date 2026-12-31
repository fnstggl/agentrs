# Replaying the paired-edit practice records

Run from evidence with the original 500 raw batches, source key and index.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m intervals.review.lesson_check intervals/.cache/lessons
python -m unittest -v intervals.review.test_lesson_check
```

The reader has no project imports. It uses Python and NumPy random
streams as specified to regenerate the public practice design, replies
and proposal draws. The simulated device is used only to reconstruct
observations. Proposal generation receives a stream index, input logs
and the first 16 signed replies. It uses the index for its own random
stream. The later 16 input logs are known when predicting. Their replies
are reconstructed after checking the pre-reply fields.

The independent numerical implementation evaluates the 2,592 ordered
raw assignments, then all four 105-expression changes and 12 wirings
in the prescribed sweep. It checks both signs of every loss, including
the complete cost-array digests. It reconstructs both shortlisted
sites from scratch, collapses equal paid signals after stable sorting,
draws and shuffles the 16 alternatives per site, and enumerates their
Cartesian product in row-major order. The execution tests compare
against direct scalar recurrence for all 12 wiring choices. Further
tests exercise positive sign ties, changed future designs, falsified
controls, altered forecasts and relabeled utilities, including attempts
that recompute the prefix digest.

The receipt reports signed cost pairs across all stages, forecast
ticks, two realized labels per joint edit and case counts. Each exact
or perfect count refers to at least one proposal within an investigation,
except `exact_start`, which refers to the common parent. A flat label
means all 256 alternatives earned the same corresponding count.

The source key, complete chunk order, index, each `before` digest and
the signed prediction bytes are checked. The archive commits whole
batches after the replies. Agreement supports logical reconstruction
from the earlier information and cannot certify a separate timestamp
for each forecast. The raw identifier can recover a simulated device
from the public generator. This check does not inspect the eventual
learner's feature access, training, deployment, timing or generalization.
The reviewer authored the separate conventional inverse solver. Neither
that solver nor any production implementation runs in this replay.
