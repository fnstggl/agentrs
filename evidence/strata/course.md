# Practice preference predictions

All eight independent histories completed the [scheduled practice](pricing.md).
The [independent reconstruction](review/question_review.md) matched
every feature and both horizon targets, all 80 data blocks and all
16 model and optimizer states. The explicit pairwise-loss derivative
agrees within 2.3 × 10⁻¹⁶. The second question was fixed, so this is
an experiment about scoring possible questions given a companion.

## New conditional openings from the same practice source

100 openings after each history. Same 48 choices in every row.
Values are average improvements in best single-response-vector
agreement in percentage points. The right column subtracts the
performance of the companion alone. Neither column is a score on
the new two-band task. These diagnostics do not select models for it.

| Choice rule | Alone | With companion |
|---|---:|---:|
| Untrained network |9.521|13.218|
| Rotated rewards |16.345|18.429|
| Question text only |21.463|22.812|
| Highest entropy |24.195|26.074|
| Direct simulation |24.754|26.738|
| 100 practice lessons |24.562|26.446|
| 1,000 practice lessons |25.037|26.922|
| Average of all candidates |14.896|16.326|
| Best after seeing the measured outcomes |26.768|29.028|

The final predictor's mean squared errors correspond to root mean
square errors of 4.89 points for both tasks. Direct simulation using
the small bank gives 9.57 and 7.85 points. Better prediction of levels
translates into a small difference in selected utility. Versus direct
simulation the immediate difference is 0.283 points and positive on
all eight histories. The companion difference is 0.184 points, positive
on seven. The measured criterion itself uses a sample of 128 independent
conditional copies to form the selectable candidates and estimate their
benefit. Changes in that finite sample can therefore change the ranking.
There is no proof of an advantage under the full distribution.

The text-only control cannot use bank-dependent columns in its score.
However, the 16 extra *practice offers* depend on forecast disagreement.
Changing the bank changed all 16 edited texts in a review fixture.
The new assessment buyer therefore uses an unconditional bank for its
whole design procedure. This distinction is important when comparing
the validation score and the performance of that buyer.

## Cost and reproduction

The 8,000 lessons used 70,524,297 scalar readings and 2,518,921,504
pulses. The supplied practice prior was evaluated on 1,196,358,984
question and hypothesis pairs. There were 47,853,248 internal planning
forecasts, 3,200 updates per arm, 133.90 seconds of CPU for generating
examples and 36.45 seconds for training. The independent validation
openings used another 7,054,842 readings and 13.97 seconds of CPU.
Peak recorded worker memory was 337,296 KiB. The bills exclude separate
audit time, tools, evaluation on the larger tasks and development.

From evidence with single-threaded BLAS, a C++17 compiler and PyTorch,
reconstruct the summary and predictions from the public record.

```sh
sha256sum -c strata/course.sha256
python -m strata.course summary | cmp - strata/course.json
python -m strata.review.question_checks | cmp - strata/review/question_checks.json
python -m strata.review.question_replay | cmp - strata/review/question_replay.jsonl
```

For a new timed run, keep the historical archives intact and use an
isolated copy without course outputs. The practice runner resumes by
100-lesson blocks, and fitting by the 100 and 1,000 lesson checkpoints.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p strata/.cache
export STRATA_VALUE_LIB="$PWD/strata/.cache/value.so"
g++ -O3 -std=c++17 -fPIC -shared strata/value.cpp -o "$STRATA_VALUE_LIB"
python -m unittest strata.test_value strata.test_utility
python -m strata.tutor 0 1 2 3 4 5 6 7
python -m strata.course 0 1 2 3 4 5 6 7
```
