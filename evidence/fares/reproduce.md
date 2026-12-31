# Reproducing the fare experiments

Use the evidence directory in a clean checkout. Measurements
used CPython 3.12.14, NumPy 2.5.4, PyTorch 2.15.0+cpu,
SciPy 1.16.3 and GCC 14.2. Exact ranking digests depend on
the numerical environment. No external data or weights needed.

```bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=work/.cache/fares
mkdir -p "$d"
export FARE_CENSUS="$PWD/$d/alias_count.so"
export FARES_READ_LIB="$PWD/$d/read_guide.so"
g++ -Wall -Wextra -std=c++17 -O3 -march=native -shared -fPIC fares/exchange.cpp -o "$d/exchange.so"
g++ -O3 -std=c++17 -march=native -shared -fPIC fares/review/rival.cpp -o "$d/rival.so"
g++ -Wall -Wextra -std=c++17 -O3 -march=native -shared -fPIC fares/guide.cpp -o "$d/guide.so"
g++ -std=c++17 -O3 -shared -fPIC fares/review/read_guided.cpp -o "$FARES_READ_LIB"
g++ -std=c++17 -O3 -mpopcnt -shared -fPIC fares/review/alias_count.cpp -o "$FARE_CENSUS"
python -B -m fares.rebuild
python -B -m unittest fares.test_source fares.test_search fares.review.test_rival fares.review.test_ability fares.review.test_alias fares.review.test_read fares.review.test_read_learn fares.review.test_read_guided fares.review.test_read_reuse fares.review.test_read_lifecycle fares.review.test_read_end fares.review.test_read_choice fares.test_learning
python -B -m fares.results
python -B -m fares.effects
python -B -m fares.follow
```

The rebuild recomputes both practice trajectories from scratch
against their step hashes and the archived metadata. No held-out
score enters either update. With an existing checkpoint it resumes
or verifies the checkpoint. For a full replay start in a separate
clean checkout. Two independent fresh exports were tested. The
first reproduced the model and gradients but serialized some
shared metadata keys differently. Preserving the original insertion
order, key sharing and history-zero restart in the rebuild gave
byte equality on all 96 local checkpoints. Historical storage
metadata is carried over to permit exact comparison. It is not
a measurement of the current rebuild.

The three results modules recompute the tables and refuse to
replace mismatched archives. Tests and replay use no network.
See [controls](review/read.md), [conditional upper](review/alias.md),
[practice](review/read_learn.md), [search](review/read_guided.md),
[late and service](review/read_lifecycle.md), [transfer](review/read_reuse.md),
[link learning](review/read_choice.md) and [buyer](review/read_end.md)
for independently implemented checks. The rebuild above supersedes
the more manual checkpoint recipes in those notes.

For a new raw development run use a new directory with the source
files, separate empty cache and no prior fare measurements. The
following order lists the producer commands. They resume saved
units when run against existing measurements. Never replace a
measured campaign in place. New timings change receipt bytes.

```bash
buyers=(plain pairs star active rival)
python -B -m fares.exposure
python -B -m fares.buy "${buyers[@]}"
python -B -m fares.fit "${buyers[@]}"
python -B -m fares.grade base "${buyers[@]}"
python -B -m fares.alternative "${buyers[@]}"
python -B -m fares.grade alt "${buyers[@]}"
python -B -m fares.reach "${buyers[@]}"
python -B -m fares.results
python -B -c 'from fares.train import train; train(0,False,1000)'
python -B -m fares.train 0 1 2 3 4 5 6 7
python -B -m fares.validate
python -B -m fares.guided "${buyers[@]}"
python -B -m fares.grade guided "${buyers[@]}"
python -B -m fares.attain "${buyers[@]}"
python -B -m fares.causal "${buyers[@]}"
python -B -m fares.effects
python -B -m fares.late
python -B -m fares.service
python -B -m fares.reuse
python -B -m fares.isolate
python -B -m fares.tutor 0 1 2 3 4 5 6 7
python -B -m fares.question
python -B -m fares.follow
```

The original run distributed separate histories and buyers across
workers, each with one computational thread and a distinct output.
Acquisition uses noisy replies only. Grading is separate from
inference. The program reader and independent VM verify the
restricted artifact and refit, without proving process isolation.
