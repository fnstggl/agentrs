# Replay the shared meter

From the evidence directory with Python 3.12.14, NumPy 2.5.4, CPU
PyTorch 2.15.0 and a C++17 compiler. Use a new directory for each
reconstruction. Original measurements total 1,657 JSON records
including source fingerprints and practice measurements across
eight base64 chunks of one XZ stream. No learned parameters or
optimizer files are distributed.

```sh
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=$(mktemp -d)
python -m aggregate.archive unpack "$d"
python -m aggregate.archive match "$d"
python -m aggregate.report "$d" | cmp - aggregate/report.json
python -m aggregate.upper "$d" | cmp - aggregate/upper.json
python -m aggregate.analyze "$d" | cmp - aggregate/results.json
python -m aggregate.review.panel "$d" | cmp - aggregate/review/panel.json
python -m aggregate.review.upper_check "$d" | cmp - aggregate/review/upper_check.json
python -m aggregate.service_check | cmp - aggregate/service.json
python -m aggregate.review.service_audit | cmp - aggregate/review/service_audit.json
python -m aggregate.portable_check
```

These checks recover the measured results and use the original timings.
For a full fresh run, create a separate folder. The original blind
design used a file with an extra trailing newline. The [reader](review/panel.md)
recognizes that exact historical digest. Matching permits only that
difference in the fixed acquisition key. Timing and memory measurements
will vary. Do not overwrite the frozen evidence.

```sh
d=$(mktemp -d)
export AGGREGATE_SPARSE_LIB="$d/sparse.so"
g++ -std=c++17 -O3 -march=native -fPIC -shared aggregate/sparse.cpp -o "$AGGREGATE_SPARSE_LIB"
python -m unittest aggregate.test_count_design aggregate.test_sparse aggregate.test_marginal aggregate.test_anticipate aggregate.test_portable
python -m aggregate.live "$d/obs" uniform variance integrated fixed --limit 3
python -m aggregate.live "$d/obs" uniform variance integrated fixed
python -m aggregate.paired "$d/obs"
python -m aggregate.pilot "$d/obs" "$d/pilot" uniform variance integrated fixed paired
python -m aggregate.practice_data "$d/practice"
python -m aggregate.train "$d/practice" "$d/live" live 5
python -m aggregate.train "$d/practice" "$d/live" live
python -m aggregate.train "$d/practice" "$d/single" single
python -m aggregate.train "$d/practice" "$d/shuffled" shuffled
python -m aggregate.train "$d/practice" "$d/parity" live
python -m aggregate.transfer "$d"
python -m aggregate.upper "$d" | cmp - aggregate/upper.json
python -m aggregate.anticipate "$d"
python -m aggregate.archive match "$d"
python -m aggregate.review.training "$d" | cmp - aggregate/review/training.json
python -m aggregate.review.selection "$d" | cmp - aggregate/review/selection.json
python -m aggregate.review.joint "$d" | cmp - aggregate/review/joint.json
python -m aggregate.service "$d"
python -m aggregate.review.service_audit "$d" | cmp - aggregate/review/service_early.json
```

The match command checks non-timing content, including every practice
loss, gradient norm and parameter hash. The last command checks the
early service program supplement against the saved request archive
and the reconstructed checkpoint. The [transfer replay](portable_decision.md)
reads the archived donor observations. The term transfer test is
separate from the editor application files named `transfer`.
