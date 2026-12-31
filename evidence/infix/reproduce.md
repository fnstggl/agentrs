# Reproduce the infix development screen

Use Python 3.12, NumPy 2.5.4 and GCC with C++17 and native 128-bit
integers. From evidence, use a new output directory. The independent
audits reconstruct the observed choices and grades. Neither grader
reads any practice data.

```sh
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
d="$(mktemp -d)"
export INFIX_PRIOR_LIB="$d/prior.so" INFIX_REVIEW_LIB="$d/nomination.so"
g++ -std=c++17 -O3 -march=native -fPIC -shared infix/review/prior.cpp -o "$INFIX_PRIOR_LIB"
g++ -std=c++17 -O3 -march=native -fPIC -shared infix/review/nomination.cpp -o "$INFIX_REVIEW_LIB"
python -m infix.archive unpack "$d/public"
python -m infix.report "$d/public" | cmp - infix/report.json
python -m unittest infix.test_device infix.test_condition infix.review.test_prior \
    infix.review.test_calibrate infix.review.test_preflight_check \
    infix.review.test_adaptive_check infix.review.test_screen_check infix.review.test_nomination
python -m infix.review.preflight_check | cmp - infix/review/preflight_check.json
python -m infix.review.calibration_check | cmp - infix/review/calibration_check.json
python -m infix.review.adaptive_check | cmp - infix/review/adaptive_check.json
python -m infix.review.screen_check "$d/public" | cmp - infix/review/screen_check.json
python -m infix.review.nomination "$d/public/acquire" | cmp - infix/review/nomination.json
```

An optional new acquisition and deployment run costs additional
purchases. Match the decision and measurement fields, excluding
clocks and memory. The initial trial divided each phase by group
ranges 0..5, 6..10 and 11..15. Numerical identities are for the
same runtime.

```sh
for phase in acquire 16 32; do
    python -m infix.screen "$d/run" "$phase"
done
python -m infix.archive match "$d/run"
```
