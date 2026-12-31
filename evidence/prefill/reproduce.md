# Reproduce the shared memory screen

Run from the evidence directory with Python 3.12.14, NumPy 2.5.4,
PyTorch 2.15.0 on CPU and a GCC-compatible C++17 compiler. Use a
fresh local directory for replication. The measured cold run
used the sources recorded in each of its nine key files.

```sh
set -eo pipefail
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=$(mktemp -d)
export PREFILL_PRIOR_LIB="$d/libprior.so"
g++ -std=c++17 -O3 -march=native -fPIC -shared prefill/review/prior.cpp -o "$PREFILL_PRIOR_LIB"
python -m unittest prefill.test_device prefill.review.test_visibility_check prefill.review.test_structured prefill.test_screen prefill.review.test_prior prefill.review.test_screen_check prefill.test_credit
python -m prefill.review.visibility_check | cmp - prefill/review/visibility_check.json
python -m prefill.archive unpack "$d/recorded"
python -m prefill.report "$d/recorded" | cmp - prefill/report.json
python -m prefill.review.screen_check - prefill/report.json | cmp - prefill/review/screen_check.json
for buyer in fixed cluster information; do
    for phase in buy 16 32; do
        python -m prefill.screen "$d" "$buyer" "$phase"
    done
done
python -m prefill.archive match "$d"
python -m prefill.lessons "$d/lessons" 0 500
python -m prefill.lessons "$d/lessons"
python -m prefill.learn "$d" live 50
for run in live parity individual blind shuffled; do
    python -m prefill.learn "$d" "$run"
done
```

The archive match omits run-specific timing and peak memory.
Small floating-point differences can affect acquisitions. Use the
recorded purchases for fixed-transcript solver comparisons and
investigate any disagreement before making an identity claim.
The practice history index covers the raw observations and
pre-outcome forecasts, excluding the timing fields.
Do not load weights from other sources.
