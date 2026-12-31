# Reconstruct the interval pilot

From evidence on the research branch with Python 3.12, NumPy
2.5.4 and a C++17 compiler. The original machine allowed four
CPU threads and 32 GiB. Each process used one numerical thread.

```sh
set -eo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d="$(mktemp -d)"
export INTERVAL_COST_LIB="$d/cost.so" INTERVAL_SEARCH_LIB="$d/search.so"
g++ -std=c++17 -O3 -march=native -shared -fPIC intervals/alternatives.cpp -o "$INTERVAL_COST_LIB"
g++ -std=c++17 -O3 -march=native -shared -fPIC intervals/search.cpp -o "$INTERVAL_SEARCH_LIB"
python -m unittest intervals.test_device intervals.test_optimizer intervals.test_search \
    intervals.review.test_intervention intervals.review.test_interval_check \
    intervals.review.test_support_check intervals.review.test_pilot_check
python -m intervals.archive unpack "$d/public"
python -m intervals.report "$d/public" | cmp - intervals/report.json
python -m intervals.review.interval_check "$d/public" | cmp - intervals/review/interval_check.json
python -m intervals.review.impulse
cmp intervals/probes.json intervals/review/probes.json
python -m intervals.review.late_probe | cmp - intervals/review/probes.json
python -m intervals.review.intervention | cmp - intervals/review/intervention.json
python -m intervals.review.support_check "$d/public" | cmp - intervals/review/support_check.json
python -m intervals.review.pilot_check "$d/public" | cmp - intervals/review/pilot_check.json
```

An optional full recomputation uses a new directory. Charge this
separately. The final check compares scientific fields, omitting
clocks and process peaks.

```sh
python -m intervals.feasibility "$d/run/visibility" | cmp - intervals/visibility.json
for design in active dense fixed; do
    for phase in fit 16 32; do
        python -m intervals.trial "$d/run" "$phase" "$design"
    done
done
python -m intervals.archive match "$d/run"
```
