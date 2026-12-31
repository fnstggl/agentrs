# Reproduce the width screen

Run from evidence with Python 3.12.14, NumPy 2.5.4, the existing CPU
environment and a C++17 compiler. Use a new scratch directory. None of
the commands requires a service or changes a previous run.

```sh
set -eo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export SPACING_CHECK=$(mktemp -d)
r="$SPACING_CHECK"
export SPACING_RIVAL_LIB="$r/ordered.so"
g++ -std=c++17 -O3 -fPIC -shared spacing/search.cpp -o "$r/search.so"
g++ -std=c++17 -O3 -fPIC -shared spacing/cover.cpp -o "$r/cover.so"
g++ -std=c++17 -O3 -fPIC -shared spacing/review/ordered.cpp -o "$SPACING_RIVAL_LIB"
python -m spacing.preflight "$r/measurement.json"
cmp "$r/measurement.json" spacing/preflight.json
python -m spacing.archive unpack "$r/first"
python -m spacing.report | cmp - spacing/report.json
python -m spacing.review.check_width | cmp - spacing/review/check_width.json
python -m spacing.review.check_paired | cmp - spacing/review/check_paired.json
python -m spacing.review.scan_check | cmp - spacing/review/scan_check.json
python -m spacing.scan_lock | cmp - spacing/scan_lock.json
python -m spacing.ordered_check | cmp - spacing/ordered_check.json
python -m spacing.rank | cmp - spacing/rank.json
python -m spacing.review.check_rank | cmp - spacing/review/check_rank.json
python -m spacing.overlap "$r/cover.so" | cmp - spacing/overlap.json
python -m spacing.review.block8 | cmp - spacing/review/block8.json
python -m spacing.review.check_overlap | cmp - spacing/review/check_overlap.json
python -m unittest spacing.test_pilot spacing.review.test_instrument \
  spacing.review.test_ordered spacing.review.test_check_width \
  spacing.review.test_check_paired spacing.review.test_check_rank \
  spacing.review.test_block8 spacing.review.test_check_overlap test_graph work.test_route
```

To rerun the optimizer from recorded replies and check candidate tables
and active choices, allow about 107 CPU seconds. Recompile with the
same standard library for deterministic shuffle order.

```sh
python -m spacing.replay "$r/search.so" | cmp - spacing/replay.json
python -m spacing.review.ordered_panel lock "$r/ordered"
python -m spacing.review.ordered_panel grade "$r/ordered"
cmp "$r/ordered/ordered_locks.json" spacing/review/ordered_locks.json
cmp "$r/ordered/ordered_grades.json" spacing/review/ordered_grades.json
```

As a separate alternative for research reproduction, regenerate the
local solver's 120 measurement tapes from the simulator. The first
command deliberately stops after two units. The next resumes and
counts them once. The original timing receipt is kept. The last
comparison ignores clocks and process memory.

```sh
python -m spacing.pilot "$r/redraw" infer "$r/search.so" 2
python -m spacing.pilot "$r/redraw" infer "$r/search.so"
python -m spacing.pilot "$r/redraw" assess
python -m spacing.archive match "$r/redraw"
```
