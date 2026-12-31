# Reproduce the selective comparison

Run in evidence with the [same numerical environment](reproduce.md).
These comparisons depend on the archived purchases, original controls
and both training sets. No model tensors are part of the distribution.

```sh
set -eo pipefail
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=$(mktemp -d)
r=$(mktemp -d)
export PREFILL_PRIOR_LIB="$d/libprior.so" PREFILL_PARTIAL_LIB="$d/libpartial.so"
g++ -std=c++17 -O3 -march=native -fPIC -shared prefill/review/prior.cpp -o "$PREFILL_PRIOR_LIB"
g++ -std=c++17 -O3 -march=native -fPIC -shared prefill/review/partial.cpp -o "$PREFILL_PARTIAL_LIB"
for part in archive learned_data select_data fragment_data; do
    python -m prefill."$part" unpack "$r"
done
python -m prefill.select_report "$r" | cmp - prefill/select_report.json
python -m prefill.archive unpack "$d"
cp -R "$r/lessons" "$d/lessons"
python -m prefill.learn "$d" live
python -m prefill.options "$d/options" 0 500
python -m prefill.options "$d/options"
python -m prefill.retain "$d" live 50
for run in live parity individual shuffled blind predictive; do
    python -m prefill.retain "$d" "$run"
done
for buyer in information cluster fixed; do
    python -m prefill.select "$d" "$buyer"
    for n in 16 32; do
        python -m prefill.judge "$d" "$buyer" "$n"
    done
done
python -m prefill.late "$d" controls
cp -R "$r/consequences" "$d/consequences"
for phase in replacement followup; do
    python -m prefill.late_recover "$d" "$phase"
done
python -m prefill.select_data match "$d"
for phase in reuse recipient; do
    python -m prefill.reuse "$d" "$phase"
done
python -m prefill.fragment_data match "$d"
python -m prefill.review.options_check "$d/options" | cmp - prefill/review/options_check.json
python -m prefill.review.retain_check "$d" | cmp - prefill/review/retain_check.json
python -m prefill.review.select_check "$r" "$d" | cmp - prefill/review/select_check.json
python -m prefill.review.late_check "$d" | cmp - prefill/review/late_check.json
python -m prefill.review.reuse_check "$r" "$d" | cmp - prefill/review/reuse_check.json
```

The three [invalid partial grades](alias.md) are copied only to preserve
the historical archive for comparison. The independent late reader
compares every one with the projection from the repaired records.
Running the rejected original consequences phase in a new workspace
should raise at the first differing grade. It is excluded from the
reconstruction above. Timings and peaks in fresh runs can vary.
Use a separate fresh directory for the first experiment's optimizer
records. The archive helpers refuse to overwrite changed files.
