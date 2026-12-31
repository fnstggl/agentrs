# Voting network development screen

[Decision](decision.md) · [Experiment](plan.md) · [Buyers](screen.md) · [Pooled search](pooled.md) · [Constraint search](review/rival.md) · [Later evidence](reserve.md)

From the evidence directory, use Python 3.12.14, NumPy 2.5.4,
GCC 14.2, x86-64 and the same standard library and math runtime
for exact replay of compiler and numerical choices. Keep local
artifacts under the ignored work directory.

```sh
set -e
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=work/.cache/quorum
mkdir -p "$d"
g++ -O3 -std=c++17 -Wall -Wextra -mpopcnt -fPIC -shared quorum/sweep.cpp -o work/.cache/quorum/sweep.so
g++ -std=c++17 -O3 -march=native -fPIC -shared quorum/review/rival.cpp -o work/.cache/quorum/rival.so
g++ -std=c++17 -O3 -mpopcnt -Wall -Wextra -fPIC -shared quorum/census.cpp -o work/.cache/quorum/census.so
sed 's/steps>4000000/steps>120000000/' quorum/census.cpp | g++ -O3 -mpopcnt -fPIC -shared -std=c++17 -x c++ - -o work/.cache/quorum/extended.so
export QUORUM_ROW_CHECK="$d/row.so"
g++ -std=c++17 -O3 -fPIC -shared quorum/review/row_check.cpp -o "$QUORUM_ROW_CHECK"
python -B -m quorum.results
python -B -m unittest quorum.test_source quorum.test_search quorum.test_audit quorum.review.test_world_read quorum.review.test_ambiguity quorum.review.test_rival quorum.review.test_reserve_read
```

The summary recomputes and compares immutable results. The
tests include an interrupted four-unit archive and a complete
retry with matching bytes.

## Independent checks

* [Aliasing and analytical limits](review/ambiguity.md)
* [Single-row replacements](review/read_row.md)
* [Graph execution, scoring and search](review/read_deploy.md)
* [Rival buyer tapes and challenger grades](review/read_rival.md)
* [Fresh service, late and recipient reconstruction](review/reserve_read.md)

The reader notes contain additional standalone replay commands
and limitations. The solver author also provided separate stress
fixtures. Reviewer clocks and isolation are not independently
attested. All checks here are internal.

## New measurements

Run the following after compilation on a separate copy without
the previous archives, extended.json or cached units. Existing
archives are reused as checkpoints. The original stored costs
and hashes refer to the measured run. Remeasurements can change
timing, memory and digests even with identical predictions.

```sh
buyers="plain balanced sparse active code rival"
python -B -m quorum.buy $buyers
python -B -m quorum.fit $buyers
python -B -m quorum.grade base $buyers
python -B -m quorum.domain base minimum,sweep $buyers
python -B -m quorum.challenge $buyers
python -B -m quorum.grade challenge $buyers
python -B -m quorum.domain challenge compatible $buyers
python -B -m quorum.census
python -B -m quorum.complete
python -B -m quorum.reserve service late
python -B -m quorum.reuse
python -B -m quorum.results
```

The second counting method checks four informative schedules,
both deadlines and both dynamic laws. It enumerates a whole
second-round output by selecting a triple and assigning the
first-round sources of each required current parent together.
Follow already assigned rows first. All three contributors
must agree with the output in at least two places at each
order. The delay choice remains open until resolving that
row. With no remaining outputs, all rows and delays are
assigned and each canonical solution has exactly one path.
The extra build allows up to 120 million visits for the five
unfinished checks after an initial four million each. It is
an examiner calculation. It does not change a single choice
or credit extra work to the competitors.
