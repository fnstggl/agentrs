# Reproducing the renderer screen

Use Python 3.12, NumPy 2.5.4 and GCC 14.2 from the evidence
directory. Numerical thread count is part of the fixture.
Measured archives are immutable. These commands reuse existing
units. For new timings take a clean scratch copy of the source
without measured top-level palette archives or work caches.
Keep all review files. Machine-dependent near ties may affect
release identity, which is why full per-case bytes are included.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p work/.cache/palette
g++ -std=c++17 -O3 -march=native -ffp-contract=off -shared -fPIC palette/review/active.cpp -o work/.cache/palette/active.so
python -m unittest $(find palette -name 'test*.py' | sed 's#/#.#g;s/.py$//') work.test_route work.test_regression
python -m palette.review.capacity | cmp - palette/review/capacity.json
python -m palette.review.passive | cmp - palette/review/passive.json
python -m palette.review.active_limit | cmp - palette/review/active_limit.json
set -- editing cover split active
python -m palette.buy "$@"
python -m palette.fit "$@"
python -m palette.grade fit "$@"
python -m palette.rivals "$@"
python -m palette.grade rivals "$@"
python -m palette.rebuild "$@"
python -m palette.service fit
python -m palette.service grade
python -m palette.results
python -m palette.review.palette_read | cmp - palette/review/palette_read.json
python -m palette.review.palette_read --stage rivals | cmp - palette/review/palette_rivals_read.json
python -m palette.review.service_read | cmp - palette/review/service_read.json
```

The final three comparisons apply to the archived measurements,
including recorded CPU totals. Use the [readback](review/palette_read.md)
for scope. The [quota count](review/quota.md) and [message
algorithm](review/active.md) are competing development solvers.
The latter's separate engineering script produces its own
measurements. The [decision](decision.md) uses the study panel
only. None of these scripts accesses a confirmation set.
