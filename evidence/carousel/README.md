# Reproducing the carousel experiments

Start with [the decision](decision.md) and [the source](plan.md).
All experiments are simulated. From the evidence directory use
Python 3.12.14, NumPy 2.5.4 and GCC 14.2 on x86-64. Use a
compatible CPU and numerical runtime for byte-level replay.
Keep binaries, private checkpoints and temporary banks local.

```sh
set -e
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=work/.cache/carousel
mkdir -p "$d"
for name in motion contact compose
do
  g++ -std=c++17 -O3 -march=native -fPIC -shared "carousel/$name.cpp" -o "$d/$name.so"
done
g++ -std=c++17 -O3 -march=native -fPIC -shared carousel/review/rival.cpp -o "$d/rival.so"
for name in read_column read_factor practice_motion sequence_motion
do
  g++ -std=c++17 -O3 -fPIC -shared "carousel/review/$name.cpp" -o "$d/$name.so"
done
export CAROUSEL_READ_COLUMN="$d/read_column.so" CAROUSEL_READ_FACTOR="$d/read_factor.so"
export CAROUSEL_MOTION="$d/practice_motion.so" SEQUENCE_MOTION="$d/sequence_motion.so"
python -B -m carousel.results
python -B -m carousel.diagnostics
python -B -m carousel.train 0 1 2 3 4 5 6 7
python -B -m carousel.matched 0 1 2 3 4 5 6 7
python -B -m unittest carousel.test_source carousel.test_search carousel.test_credit $(find carousel/review -name 'test*.py' |sed 's/\.py$//;s/\//./g'|sort)
```

The two summary commands recompute rather than replace existing
records. The training commands reconstruct private state if
needed and verify the public seals. The original timing fields
bind each reconstructed chain. These fields cannot measure the
time needed for new verification. Stopping between complete units
or training batches and running the same command reuses the
already saved work. The training restoration test includes the
effect of one further update.

## Independent checks

For deeper verification, run the commands in each reader report.
The scope of each check differs. None asserts clock authenticity,
external sign-off or end-to-end process isolation.

* [Public mechanics, prefix choices, exact support and baseline grades](review/read.md),
  [mathematical limits](review/carousel_limits.md) and
  [remaining terminal uncertainty](review/read_terminal.md)
* [Single-command buyer](review/single.md), [general search](review/search_read.md),
  [factor competitor](review/rival.md) and [restricted forecasts](review/extra.md)
* [Initial training](review/practice_read.md), [two contacts](review/read_contact.md),
  [sequential generation](review/sequence_read.md),
  [credit with compatible anchors](review/matched_read.md),
  [updated decisions](review/revised_read.md) and [deployment](review/read_assembly.md)
* [Later observations](review/read_late.md), [stripped transfer](review/reuse_read.md)
  and [service](review/service_read.md)

## Fresh measurement

In a separate output tree with the same project code, compiled
libraries, no old unit caches and no carousel output archives,
execute the producers in this order. On the published records
producer commands reuse immutable archives. Training parameters
are rebuilt from measured practice histories as needed. Timing,
memory and file digests may differ on a fresh measurement. Use
the functional checks above when comparing results.

```sh
buyers="plain pulse pairs mixed single rival"
histories="0 1 2 3 4 5 6 7"
python -B -m carousel.buy $buyers
python -B -m carousel.fit $buyers
python -B -m carousel.grade base $buyers
for stage in challenge restrict
do
  python -B -m "carousel.$stage" $buyers
  python -B -m carousel.grade "$stage" $buyers
done
python -B -m carousel.train $histories
python -B -m carousel.release $buyers
python -B -m carousel.grade contact $buyers
python -B -m carousel.coverage $buyers
python -B -m carousel.assembly $buyers
python -B -m carousel.grade assembly $buyers
python -B -m carousel.reach $buyers
python -B -m carousel.matched $histories
python -B -m carousel.revised $buyers
python -B -m carousel.grade revised $buyers
python -B -m carousel.results
python -B -m carousel.reserve late reuse
python -B -m carousel.late
python -B -m carousel.reuse
python -B -m carousel.service
python -B -m carousel.diagnostics
```
