# Replaying the filter screen

Bash from the evidence directory on the same architecture using
Python 3.12, NumPy 2.5.4 and GCC 14.2. Use a disposable clean
archive of this revision. All records are public simulations.
No trained weights. Do not overwrite any recorded receipts.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p work/.cache/despike
time g++ -Wall -Wextra -std=c++17 -O3 -march=native -fPIC -shared despike/majority.cpp -o work/.cache/despike/majority.so
time g++ -O3 -std=c++17 -march=native -shared -fPIC despike/review/rival.cpp -o work/.cache/despike/rival.so
time g++ -O3 -std=c++17 -march=native -fPIC -shared despike/review/rival_check.cpp -o work/.cache/despike/rival_check.so
python -B -m unittest $(find despike -name "test_*.py" -print |sort)
python -B - <<'PY'
from despike.records import pack,path
from despike.results import primary
from despike.supplement import collect
s,c=primary()
assert pack(s)==path('scores').read_bytes()
assert pack(c)==path('contrasts').read_bytes()
assert pack(collect())==path('supplement').read_bytes()
print("All summaries match")
PY
python -B -m despike.review.read_exposure | cmp - despike/review/read_exposure.json
python -B -m despike.review.read_service | cmp - despike/review/read_service.json
python -B -m despike.review.read_late | cmp - despike/review/read_late.json
```

The [main reader](review/read.md) checks all the primary releases.
Separate readers cover [interventions and recipients](review/read_binding.md),
[held-pair credit](review/read_credit.md) and [late and repeated
decisions](review/read_time.md). See the [completion](review/rival.md)
and [support](review/ability.md) studies for contributor checks.

For a fresh measured run in an empty output directory containing
the same code, start with the builds above. The archive writers
save each completed device before assembling a schedule and can
resume from the same command. The summary writers require an
unused destination. Times, peaks and architecture-sensitive
arithmetic can vary. Treat a new run as a separate measurement.

```sh
buyers=(plain spread cover entropy paired active rival)
python -B -m despike.exposure
python -B -m despike.buy "${buyers[@]}"
python -B -m despike.fit "${buyers[@]}"
python -B -m despike.grade base "${buyers[@]}"
python -B -m despike.alternative "${buyers[@]}"
python -B -m despike.grade alt "${buyers[@]}"
python -B -m despike.support "${buyers[@]}"
python -B -m despike.grade support "${buyers[@]}"
python -B -m despike.results
python -B -m despike.cuts
python -B -m despike.reuse
python -B -m despike.late
python -B -m despike.service
python -B -m despike.credit
python -B -m despike.supplement
```
