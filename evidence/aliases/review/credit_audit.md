# Independent credit and policy replay

This is a check of the delayed credit experiment on recorded smaller
practice episodes. The reviewer wrote an earlier conventional buyer and the
separate condition replay in this directory. The reader imports that replay
and shares PyTorch kernels, automatic differentiation and NumPy randomness
with the experiment. It imports no production trainer, value network,
condition writer or host. No new purchases, development scores or hidden
evaluation goals enter.

## Measurements

The two openings precede the 30 noisy source-edit reports. Support lengths
4, 8 and 12 cycle every six episodes. In each episode, let J be the next
ten positions, and let R(S) be the Brier loss over the last eight measured
bits after appending measured positions S to the support. The reader forms
the signed evidence sums, re-emits the frozen condition after each possible
answer, and checks all 44 features before using the measured answers. It
computes the immediate change for j as R(empty) − R(j). The delayed change
is the mean of R(h) − R(h,j) over h equal to j−1 and j−5 modulo ten.
This uses the same companion outcome with and without j. The intervention
estimates a marginal change after one more purchase. It gives no estimate
of the value of an adaptive sequence of many purchases.

All ten credit field hashes across the two splits matched. The local check
also compared the 105 blocks of 100 episodes with the concatenated records
and costs. In total 105,000 candidates yielded 210,000 ordered branches.
The offset five reverses direction on the same unordered pairs. The
210,000 branches therefore contain only 157,500 distinct unordered pairs
of paid positions. The writer processes 430,500 rows and the Brier
calculation includes 3,360,000 forecast terms, including repeated work.
All 336,000 original reports remain charged. The credit calculations
ignore 42,040 unused interior measurements and the openings.

Distinct positions can have the same mask because sampling is with
replacement. A candidate mask occurs twice in 103 training and five held
episodes. In training, 44 companion purchases repeat the candidate mask.
The two companions match each other on 26 training and three held
positions. Future masks match a candidate 212 training and seven held
times. All such measurements remain. The earlier condition used these
same 10,000 training episodes, including their future labels, during its
own fit. Thus the credit targets for training reuse a fitted writer.
The 500 held episodes are excluded from both optimizations. Some trigger
formulas recur as recorded in [the condition replay](training_audit.md).

## Policy arithmetic

All four 3,761-parameter networks start from the same seed, use the same
128,000 episode draws per fit, and visit all 10,000 available indices.
Normalization uses the training split. Only the standardized mask size
survives in the blind arm. The rotated target at j is the centered delayed
label at j−3 modulo ten. A functional network, explicit clipping and AdamW
updates reproduced 8,000 training losses and pre-clip norms exactly. No
norm exceeded three. Final weights, local normalizers and optimizer states
matched. Every held position, prediction, gain and aggregate was replayed.
Tests append the actual paid records one at a time in a float64 NumPy
calculation on three examples using the common initialization. They also
check answer denial, isolated branch changes, target rotation, blindness
and three full-parameter directional derivatives.

Results below use the delayed label, averaged over 500 held ten-way sets.
Uniform means the average of all ten available actions. The zero predictor
has mean squared error 0.000153211 on centered delayed labels. If resolved
to a single position by first-index tie breaking, its measured return is
0.0014253, separately recorded as `fixed_zero_first`.

| Choice | Achieved delayed return | Above uniform | Centered error MSE | Top ties |
|---|---:|---:|---:|---:|
| Delayed | 0.0022340 | +0.0006185 | 0.000153304 | 1 |
| Short | 0.0017577 | +0.0001421 | 0.000153395 | 0 |
| Mask size only | 0.0028430 | +0.0012275 | 0.000153062 | 171 |
| Rotated | 0.0016030 | −0.0000126 | 0.000153716 | 0 |

Delayed and short choose the same slot 384 times. Delayed wins on 59
episodes and loses on 57. Its mean difference of +0.000476 has descriptive
paired standard error 0.000493. Against mask size alone it wins on 202
and loses on 205, with mean −0.000609 and standard error 0.000792. The
reader computes these contrasts from measured returns in double precision.
Standard errors use sample standard deviation of paired differences over
500 episodes divided by the square root of 500, conditional on one shared
training history. They provide no simultaneous guarantee or replication
across training histories. The oracle chooses after seeing the noisy outcomes.
This evidence gives little support for a delayed policy advantage.

## Reproduction

Run from evidence with the experiment's CPU libraries. Each command stands
alone. The second reader reconstructs credit before checking policy fits.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest aliases.review.test_credit_audit
python -m aliases.review.credit_audit aliases > /tmp/credit_audit.json
cmp /tmp/credit_audit.json aliases/review/credit_audit.json
python -m aliases.review.preference_audit aliases > /tmp/preference_audit.json
cmp /tmp/preference_audit.json aliases/review/preference_audit.json
```

With an optional second argument `work/.cache/aliases/models`, both readers
load the frozen condition by verified fingerprint, compare local blocks
and cost records, and the second additionally checks local optimizer and
model tensors. Without local files they reconstruct the writer from the
public practice tapes and validate model and data digests. The single-thread
audit with local files used about 28.2 CPU seconds for credit and 11.7 for
a full policy replay using the verified tensors, apart from tests. A
repeat policy check for the fixed zero comparison used 14.65 seconds. The
recorded intervals total 15.07 CPU seconds for credit and 15.13 seconds for
policies. They omit some I/O. This check cannot authenticate the historical
clocks or recovery from interruption.
