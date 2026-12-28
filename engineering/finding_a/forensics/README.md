# Why the shared correction can hurt

Both analyses are post hoc. They use the exact original practice seeds
421–424. The original study panel, the new random-support diagnostic panel
and the intervention panel are three separate samples. Generate study.json
with study.py on the same installation before running these commands from
engineering/. Use fresh output paths.

    OPENBLAS_NUM_THREADS=1 python3 -B finding_a/forensics/replay.py study.json details.json
    OPENBLAS_NUM_THREADS=1 python3 -B finding_a/forensics/intervene.py study.json arms.json

## Replaying the old panel

The replay verifies all checkpoint digests and label counts, then checks
reported errors at 8 and 32 and regret at 32 against the saved settings.
It crosses readers with both recorded sets of 32 observations. For a trained
reader N and ridge R, denote error by E(reader, collector). The total change
E(N,N) − E(R,R) is the sum of E(R,N) − E(R,R) and E(N,N) − E(R,N).
The other order is also stored. Neither ordering assumes no interaction.

At 2,048 the switch change is −.0309 = −.0347 + .0038. On wave it is
+.0225 = −.0160 + .0385. At the identical initial eight, changes are
+.0762 and +.0469. Each family has only 16 worlds. All the endpoint switch
regret difference comes from world 7 (zero-based). Omitting wave world 14
changes the corresponding mean regret difference from −.0348 to −.0036.

## What the weights learned

Use untouched random supports of size 8–31 and 24 other queries per task,
as in practice. The sample starts at world seed 750000000. Across the three
practice families, mean loss over 256 fresh worlds each is .60546, .60231,
.60089, .60157, .58693 for 0, 32, 128, 512 and 2,048 previous tasks. All
four training seeds improve at the endpoint. This is the normalized half
squared error optimized by science.py. The saved first-32 loss is a separate
diagnostic on the first 32 episodes of each practice stream, seen by every
trained checkpoint and unseen at zero. The gradient statistics summarize
ordinary practice gradients on the fresh diagnostic worlds. Finite differences
in intervene.py check all 168 parameters above and below the scale floor.

For raw input x set t = ‖x‖²/d. Each Gaussian projection conditional on x is
independent with variance t. Averaging over the random coefficients gives
expected response t on bend, zero on switch, saturate, joint and null, and
exp(−t) on wave. The latter follows because b+c has variance 2t. This is a
marginal expectation before observing any support examples. The network sees
the related squared norm of the standardized input.

Within each task project the neural correction onto a constant and the centered
standardized squared norm per coordinate across the 24 queries. The remaining
component is orthogonal to both. For any of these parts p and ridge error e,
its additive contribution to the change in MSE is mean(p² + 2ep). The three
contributions sum exactly. At 512 the radius component accounts for 97% of
centered correction energy on switch and wave. At 2,048 the proportion is
61% and 60%. The wave radial contribution is +.0414, partly offset by −.0248
from the remainder. Projection alone cannot identify the training cause.

## Changing the training signal

Intervene.py tests all updates on another 256 fresh worlds per family starting
at world seed 761000000. These are ordinary random supports with no adaptive
search. The first comparison included original, center bend and sign average.
Random sign and the second optimizer pass were added after reading it.

| MSE | Ridge | Original | Center bend | Random sign | Two passes | Sign average |
|---|---:|---:|---:|---:|---:|---:|
| Switch | .7512 | .7533 | .7370 | .7418 | .7487 | .6745 |
| Wave | .9949 | 1.0224 | .9738 | .9873 | 1.0147 | .8791 |
| Null | 1.4828 | 1.4891 | 1.4815 | 1.4826 | 1.4880 | 1.4032 |
| Saturate | .2256 | .2397 | .2306 | .2327 | .2445 | .2665 |
| Joint | 1.6785 | 1.6569 | 1.6401 | 1.6427 | 1.6300 | 1.3131 |
| Bend | 3.8492 | 3.5572 | 3.8484 | 3.7735 | 3.5088 | 3.0386 |

Center bend subtracts t−1 from practice bend outcomes only. This is an
oracle intervention that also changes support variance. It removes the
positive mean radius slope of the correction on switch and wave and improves
both, at the cost of nearly all the original bend gain.

Sign average computes two gradients at the same weights for y and −y, then
applies one Adam update. Ridge with zero prior flips sign, and support scale s
stays fixed. Write the neural correction as an even and an odd component
under response reversal. Up to the divisor 2 max(s,.25)², the paired loss is
mean((e + odd)² + even²). A response-independent correction can only add
error under this objective. A random sign per episode gives the same expected
objective at fixed weights. The training dynamics differ. Two passes retain
the ordinary objective and match 4,096 gradient evaluations by replaying
all original episodes in order. All trained arms use the same 88,616–89,469
distinct labels per seed. Both the two-pass and paired arms do extra work.

Sign averaging helps switch and wave even relative to the second pass,
but hurts saturate. On null it reduces the mean squared forecast from .4734
to .3822. Lower variance alone can buy a gain against ridge. These data
do not establish acquisition gains, benchmark-independent transfer, or
continued improvement with additional practice.

In both JSON files a metric summary is [mean, SE, four training-seed means].
The SE averages seeds within each world first, then uses variation over worlds.
It is conditional on these four seeds. Subscripts delta compare with ridge
unless another reference is named. Loss and MSE changes below zero favor
the intervention. Diagnostics on the same public families cannot confirm a
claim about genuinely unseen mechanisms.
