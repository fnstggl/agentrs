# Paired acquisition practice readback

All 1,288 chunks match the practice ledger, including the exception
predictor hashes and row order. Each of eight histories has 10,000
training devices followed by 256 validation devices. Reconstructing the
raw purchases gives 188,344 charged branches on 82,048 devices. The
24,248 third branches are included whenever the chosen blind and informed
orders differ. The full price is 4,157,784 traces, 45,735,624 actions and
33,262,272 returned bits including repeated measurements charged on
common random numbers. The cost assumes every branch pays its prefix
and 12 assessments. Checkpoint generation shares their computation.

At 10,000 training devices per history, validation gives these mean
changes in two-purchase utility relative to choosing one of the two
available actions uniformly. Each estimate averages the same eight
histories and 256 validation devices per history. A feature-score tie
chooses the first action.

| Regressor | Mean change | Positive histories |
|---|---:|---:|
| Two | 0.001650 | 8 |
| One | 0.001823 | 8 |
| Blind | 0.001408 | 8 |
| Shuffled | 0.000042 | 5 |

The one-purchase target slightly outperforms the two-purchase target
on this terminal metric. Blind uses an independently charged alternative
for the first action when needed and the same response-aware procedure
for ordering the following purchase. Its validation contrast is internal
to that pair. Fully blind sequential deployment is a separate test.
There were 505 informed and 641 blind training pairs with equal features
and different two-purchase returns. The menu indices are distinct by
design, but 350 training and nine validation pairs of informed indices
instantiate the very same word. All were retained. These validation
results concern a small-device prediction proxy from observed replies.

## Reproduction

With the value checkpoints present, run from the evidence root using

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest council.review.test_value_check
python -B -m council.review.value_check
```

The second command writes canonical JSON to stdout. The optional first
positional argument replaces the default work/.cache/council/value
directory. For regenerated data use the archived value_practice and
value_theta records and a separate checkout containing the frozen
smoothed weights. Recreate the chunks in that checkout with
`python -B -m council.value_practice 0 1 2 3 4 5 6 7`. The optional
`--strict-time` also compares local telemetry with the ledger and was
used on the original checkpoints. Reproduction ignores differences in
local timing by default. All reported timing is historical.

## Coverage and limits

* Every device and branch is checked from independent seed arithmetic,
  including exception edges, paired sensor noise, menu construction,
  shared continuation and assessment samples, orientation, both
  intervention replies and the complete assessment outputs. On
  unsampled chunks this checks the recorded strength order is a
  permutation of the prescribed sample. Its exact sorting depends on
  the neural forecast.
* Forecasts, informed sorting before replies, the following sort,
  feature tensors and both measured returns are fully replayed for
  every 16th chunk and each chunk intersecting validation. These 120
  chunks cover 7,296 devices and 16,761 branches, including all 2,048
  validation devices. The independent fixed-weight forward map shares
  PyTorch linear algebra and GRU primitives. A separate NumPy float64
  pass on 48 sampled inputs differs by at most 1.02e-7 in probabilities.
  The full feature and predicted-return discrepancies are below 1e-15.
  The original frozen weights are inputs. No prior training is repeated.
* The 96 ridge fits use all committed features, responses and branch
  assignments, including the nested dose cutoffs, shuffle order and
  unchanged positions. Direct normal-equation replay exactly reproduces
  the 6,816 coefficients and 24,576 validation predictions. A separate
  augmented least-squares solution gives maximum coefficient error
  3.21e-11 and no changed validation choices. All validation metrics
  were checked, with realized reward ties counted separately. The
  checks cannot certify process isolation, generalization to deployment
  or independence of comparisons that reuse the same paired branches.
