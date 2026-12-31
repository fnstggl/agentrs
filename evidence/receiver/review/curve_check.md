# Independent Seek curve reconstruction

Use an empty local directory for `PATH` below. From the evidence root
unpack the five public archives there. The reader also checks the
learning rows of `receiver/marginal_report.json`.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m receiver.curve_data unpack PATH
python -B -m receiver.cost_data risk unpack PATH
python -B -m receiver.pair_data adaptive unpack PATH
python -B -m receiver.cost_data offers unpack PATH
python -B -m receiver.cost_data terminal unpack PATH
python -B -m unittest receiver.review.test_curve_check
python -B -m receiver.review.curve_check PATH
```

**Primary curve.** Use the program locked at 16 again at 32 with its
reversal fitted afresh. For each law and cost model, `locked.hits` in
the [receipt](curve_check.json) sums hits out of 4,096 by increasing
cap. The seven caps are 0, 1, 2, 4, 8, 16 and 32. A first crossing
requires at least 231 of 256 hits on an individual case. The eighth
`first` bin is right-censoring, meaning no crossing through 32. The
`capped` total assigns 32 to a censored case and otherwise counts
the first tested cap with a crossing. Divide by 16 for a law mean.
`falls` counts cases later falling below the threshold. The separate
`rebuilt` diagnostic substitutes a fresh program at 32 and keeps the
first six measurements unchanged. Capped means can be identical when
the number censored differs.

Live's **locked** curve reaches 90% on three Latch and one Recheck
case at 16. Thirteen Latch and fifteen Recheck cases remain censored
at 32. Only on the **rebuilt** curve do all remaining cases cross at
32. No structural case crosses by 8 under any weighting. Under every
weighting Keep, Invert and Route first cross at zero, one and two
replies respectively.

The reader replays all 80 signed Seek tapes, building each mixture
from that prefix alone. It checks the installed identity at zero,
the first sign fit, commissioning and all-quiet branches. It uses
the prior independent support and [sampling](pool_check.md) readers
for the 2,048 proposals shared across policies. It checks each sample,
distance and work digest, winning graph and sign. The independent
integer interpreter checks execution against a receiver state model
for every evaluated event. It regenerates targets, answer digests and
scores for 2,000 early fits, 800 later fresh fits and 400 frozen refits.
The final comparison includes every primary trajectory, crossing,
regression, capped count and fresh endpoint in the learning report.

Each cap's purchase counts apply to a nested prefix of the same
acquisitions. Do not add them as new purchases. The original 32 purchases
per case total 2,560 replies and 6,996 deliveries. Proposal work is
per shared sample bank. The 4 and 8 stages use 20 and 32 such banks
respectively. Bypasses are reported in `control`. The buyer's experience
stays fixed across these mixtures. The audit uses the common graph
compiler and supplied training ledgers. Timing, training, experimental
design optimization and late withholding and replay are outside this
check. Censoring is reported for these development examples only.
