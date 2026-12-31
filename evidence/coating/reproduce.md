# Reproducing the ink and isolation evidence

Use the evidence directory with Python 3.12.14, NumPy 2.5.4 and C++17
on the CPU. Use a new directory for regenerated measurements. Numerical
tapes and timings are distinct. The recorded clocks vary on repetition.

```sh
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
R=$(mktemp -d)
export COATING_INVERSE="$R/pair"
export COATING_QUOTIENT_LIB="$R/quotient.so"
g++ -O3 -std=c++17 coating/review/pair_inverse.cpp -o "$COATING_INVERSE"
g++ -O3 -std=c++17 -mpopcnt -fPIC -shared coating/review/quotient.cpp -o "$COATING_QUOTIENT_LIB"
g++ -O3 -std=c++17 -mpopcnt -fPIC -shared coating/moves.cpp -o "$R/moves.so"
g++ -O3 -std=c++17 -fPIC -shared spacing/search.cpp -o "$R/search.so"
python -m unittest coating.test_isolation coating.review.test_check_meter \
  coating.review.test_check_pilot coating.review.test_quotient \
  coating.review.test_pair_buyer test_graph work.test_route
python -m coating.preflight "$R/preflight.json"
cmp "$R/preflight.json" coating/preflight.json
python -m coating.review.check_meter | cmp - coating/review/check_meter.json
python -m coating.review.check_pilot | cmp - coating/review/check_pilot.json
python -m coating.review.check_pilot --isolated | cmp - coating/review/check_isolated.json
python -m coating.review.check_summary | cmp - coating/review/check_summary.json
python -m coating.review.check_width_tape | cmp - coating/review/check_width_tape.json
for name in exposed stamps width
do
    python -m coating.summary "$name" | cmp - "coating/${name}_report.json"
done
python -m coating.challenge grade | cmp - coating/challenge.json
```

## Exact replay

The first three commands below consume existing replies only. The
corrected coating and width replays reverse the order of all tasks,
then check every search and grade. Reproducing the inverse procedures
also regenerates their own synthetic measurements.

```sh
python -m coating.replay "$R/moves.so" | cmp - coating/replay.json
python -m coating.isolated coating replay "$R/moves.so" | cmp - coating/reverse_coating.json
python -m coating.isolated spacing replay "$R/search.so" | cmp - coating/reverse_spacing.json
python -m coating.review.pair_check | cmp - coating/review/pair_check.json
python -m coating.challenge acquire "$R/second" | cmp - coating/fresh_inverse.json
python -m coating.review.quotient_panel lock "$R/quotient"
python -m coating.review.quotient_panel grade "$R/quotient"
cmp "$R/quotient/quotient_locks.json" coating/review/quotient_locks.json
cmp "$R/quotient/quotient_grades.json" coating/review/quotient_grades.json
```

The archived material is sufficient for those checks. To independently
regenerate the two constant-tape measurement sets in fresh paths, use
these optional commands. The first five cases are saved and reused on
resumption. The result keys and digests are compared excluding timing.

```sh
for family in coating spacing
do
    native="$R/moves.so"
    if test "$family" = spacing
    then
        native="$R/search.so"
    fi
    python -m coating.isolated "$family" infer "$R/$family" "$native" 5
    python -m coating.isolated "$family" infer "$R/$family" "$native"
    python -m coating.isolated "$family" assess "$R/$family"
    python -m coating.isolated "$family" unpack "$R/saved-$family"
    python - "$R/$family" "$R/saved-$family" <<'PY'
import sys, json
from pathlib import Path
from coating.archive import listing
from work.route import canonical, digest
for name in listing():
    a,b = [json.loads((Path(p)/name).read_bytes()) for p in sys.argv[1:]]
    assert a['ix']==b['ix'] and a['sha']==b['sha']==digest(canonical(a['record']))
PY
done
```
