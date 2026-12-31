# Replaying the paging study

From the evidence directory in a disposable archive of this revision,
using Bash, GCC 14.2, Python 3.12 and NumPy 2.5.4 on the same CPU.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p work/.cache/pages
time g++ -Wall -Wextra -std=c++17 -O3 -march=native -shared -fPIC pages/exchange.cpp -o work/.cache/pages/exchange.so
time g++ -O3 -std=c++17 -march=native -shared -fPIC pages/review/rival.cpp -o work/.cache/pages/rival.so
time g++ -O3 -std=c++17 -march=native -fPIC -shared pages/review/rival_check.cpp -o work/.cache/pages/rival_check.so
export PAGES_READ_LIB=work/.cache/pages/reader.so
g++ -O3 -std=c++17 -fPIC -shared pages/review/read_exchange.cpp -o "$PAGES_READ_LIB"
python -B -m unittest $(find pages -name 'test_*.py' -print |sort)
python -B - <<'PY'
from pages.challenges import inspect
from pages.records import pack,path
assert pack(inspect())==path("challenges").read_bytes()
print("All summaries match")
PY
python -B -m pages.review.read_twin | cmp - pages/review/read_twin.json
python -B -m pages.review.read_followup | cmp - pages/review/read_followup.json
python -B -m pages.review.read_exposure | cmp - pages/review/read_exposure.json
```

See [exposure, purchases and programs](review/read.md),
[additional receivers](review/read_binding.md),
[late and service cases](review/read_time.md),
[mathematical controls](review/ability.md) and
[beam checks](review/rival.md). The following is the dependency order
for a **new** timed run, after the builds, on a copy with source code
only. Keep measured ledgers untouched. Each complete case saves once
before the next starts. Continue an interrupted job with the same
command, retaining its cache. New receipts will have different clocks.

```sh
buyers=(plain cover pairs active rival distinct)
python -B -m pages.exposure
python -B -m pages.buy "${buyers[@]}"
python -B -m pages.fit "${buyers[@]}"
python -B -m pages.grade base "${buyers[@]}"
python -B -m pages.alternative "${buyers[@]}"
python -B -m pages.grade alt "${buyers[@]}"
python -B -m pages.reach "${buyers[@]}"
python -B -m pages.results
python -B -m pages.cuts
python -B -m pages.reuse
python -B -m pages.late
python -B -m pages.focused
python -B -m pages.service
python -B -m pages.supplement
python -B -m pages.plausible
python -B -m pages.challenges
```
