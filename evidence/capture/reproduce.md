# Reproduction

Use a shell in evidence/ and the single-thread Python environment
used for [rollup](../rollup/reproduce.md). The capture code needs
NumPy and a C++17 compiler. All simulations and checks are local.
Use fresh paths for changed versions.

## Check archived records

```sh
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p capture/.cache
a=$(mktemp -d capture/.cache/check.XXXXXX)
python -m capture.visibility | cmp - capture/visibility.json
python -m capture.limits | cmp - capture/limits.json
python -m capture.review.capture_check | cmp - capture/review/capture_check.json
python -m capture.review.visibility_check | cmp - capture/review/visibility_check.json
python -m capture.review.limits_check | cmp - capture/review/limits_check.json
python -m capture.archive unpack "$a"
python -m capture.questions unpack "$a"
python -m capture.review.mass_check "$a" | cmp - capture/review/mass_check.json
python -m capture.review.screen_check "$a" | cmp - capture/review/screen_check.json
python -m unittest capture.review.test_timing_check
python -m capture.review.timing_check "$a" | cmp - capture/review/timing_check.json
python -m capture.report "$a" | cmp - capture/report.json
```

The 2,043 pilot records include all 27 file manifests. Another
242 files cover timing. Each compressed record is JSON. Model
binaries, generated libraries and console logs are excluded.
Opening a JSON object can change the order of its numeric keys.
An initial comparison of the report found that differences at
8 and 12 appeared in the opposite order for two cases. Sorting
prefixes numerically restored byte parity. Scores, prices and
measurements were identical.

## Rebuild the experiment

```sh
d=$(mktemp -d capture/.cache/repeat.XXXXXX)
export CAPTURE_SEARCH_LIB="$PWD/$d/libsearch.so"
g++ -std=c++17 -O3 -march=native -fPIC -shared capture/search.cpp -o "$CAPTURE_SEARCH_LIB"
python -m unittest capture.test_capture capture.test_control capture.test_benchmark \
  capture.test_search capture.test_support capture.test_timing capture.test_timing_grade \
  capture.review.test_capture_check capture.review.test_visibility_check \
  capture.review.test_mass_check capture.review.test_screen_check
for b in active dense axis paired
do
    python -m capture.benchmark "$d" fit "$b"
    python -m capture.support "$d" fit "$b"
    for n in 16 32
    do
        python -m capture.benchmark "$d" "$n" "$b"
        python -m capture.support "$d" "$n" "$b"
    done
done
for n in fit 16 32
do
    python -m capture.benchmark "$d" "$n" extended
done
python -m capture.archive match "$d"
python -m capture.timing "$d" fit
python -m capture.timing_grade "$d"
python -m capture.questions match "$d"
```

The pilot used a separate process per acquisition stream, and
separate processes for selection and evaluation. Repeated invocations
skip saved units. Compare fresh measurements using the match commands.
The archived report includes times and process memory. Historical
resource fields are excluded from matching fresh runs. The timing
diagnostic uses a separate intermediate grader because ordinary
deployment accepts only the two registered primary caps.
