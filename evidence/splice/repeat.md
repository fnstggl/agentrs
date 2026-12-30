# Replay from evidence

Use a fresh local checkout with Python 3.12, CPU PyTorch 2.15,
NumPy 2.5 and a C++17 compiler. Check [named returns](names.md)
separately. CPU totals can change. Only deterministic results are
checked. Local caches store checkpoints, training data and frozen
pools. No weight or native binary is in the public results. For a new
reproduction start in an independent checkout. Within the same run,
restart a stopped command with its existing cache.

```sh
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p splice/.cache
export SPLICE_COLD_LATENT_LIB="$PWD/splice/.cache/bits.so"
export FUTURE_FIT_LIB="$PWD/splice/.cache/fit.so"
export SPLICE_DELAY_LIB="$PWD/splice/.cache/delay.so"
export SPLICE_THRESHOLD_LIB="$PWD/splice/.cache/threshold.so"
c++ -O3 -std=c++17 -shared -fPIC splice/cold_latent.cpp -o "$SPLICE_COLD_LATENT_LIB"
c++ -O3 -std=c++17 -shared -fPIC lab/future_fit.cpp -o "$FUTURE_FIT_LIB"
c++ -O3 -std=c++17 -shared -fPIC splice/delay.cpp -o "$SPLICE_DELAY_LIB"
c++ -O3 -std=c++17 -shared -fPIC splice/threshold.cpp -o "$SPLICE_THRESHOLD_LIB"
python -m unittest splice.test_bits splice.test_cold_latent splice.test_edsm \
  splice.test_resume splice.test_delay splice.test_threshold splice.review.test_terminal_check \
  splice.review.test_beam_check splice.review.test_course_check \
  splice.review.test_paired_check splice.review.test_projection_check \
  splice.review.test_split_check splice.review.test_delay_check
python -m splice.obscured | cmp - splice/shortest.json
python -m splice.check_bits repeat
python -m splice.review.terminal_check | cmp - splice/review/terminal_check.json
python -m splice.course collect
python -m splice.course true
python -m splice.course rotate
python -m splice.within
python -m splice.review.check_course --local | cmp - splice/review/course_check.json
python -m splice.review.check_overlap | cmp - splice/review/overlap.json
python -m splice.review.beam_check | cmp - splice/review/beam_check.json
python -m splice.votes
python -m splice.paired
python -m splice.judge
python -m splice.reopen | cmp - splice/reopen.json
python -m splice.review.paired_check | cmp - splice/review/paired_check.json
python -m splice.project
python -m splice.project_grade | cmp - splice/projected_grade.json
python -m splice.review.check_projection | cmp - splice/review/projection_check.json
python -m splice.split | cmp - splice/split.json
python -m splice.review.split_check | cmp - splice/review/split_check.json
python -m splice.review.fiber_check | cmp - splice/review/fiber_check.json
python -m splice.delay
python -m splice.review.delay_check | cmp - splice/review/delay_check.json
python -m splice.threshold
python -m splice.review.check_threshold | cmp - splice/review/threshold_check.json
```

A synthetic test at the first delay commit tried assigning to a tuple.
It stopped before the panel. Replacing that immutable fixture with a
fresh row list fixed the harness. Scalar tests passed before the panel.
The separate counter and command-line checks exercise the stored panel.
The original one-bit prefix report remains in observed.json with the
[representative correction](prefixes.md) kept separately.
