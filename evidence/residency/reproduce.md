# Running the preview study

Python 3.12, NumPy 2.5.4 and GCC 14.2 on the shared CPU.
From the evidence directory, use one numerical thread.
Immutable archives are read if present. To measure new costs
use a separate clean source copy excluding the generated
top-level residency archives and build cache. Keep the
review folder. Floating point choices and timings may depend
on the processor, libraries and compiler.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p work/.cache/residency
g++ -std=c++17 -O3 -march=native -ffp-contract=off -shared -fPIC residency/review/rival.cpp -o work/.cache/residency/rival.so
g++ -std=c++17 -O3 -march=native -ffp-contract=off residency/review/rival_check.cpp -o work/.cache/residency/rival_check
work/.cache/residency/rival_check
python -m unittest $(find residency -name 'test*.py' | sed 's#/#.#g;s/.py$//') work.test_route work.test_regression
for test in limits quality orbits
do
    python -m residency.review.$test | cmp - residency/review/$test.json
done
set -- browse cycle adapt active
python -m residency.buy "$@"
python -m residency.fit "$@"
python -m residency.grade fit "$@"
python -m residency.rivals "$@"
python -m residency.grade rivals "$@"
python -m residency.rebuild "$@"
python -m residency.service fit
python -m residency.service grade
python -m residency.results
```

The independent [solver checks](review/rival.md) include a
separate synthetic example. The [original service error](service_start.md)
is excluded from successful grades. The arithmetic overview
reads all programs and scores and checks arm membership, links
to the tapes, replay identities and eligibility. See the reader
notes for a fresh computation of individual outcomes.
