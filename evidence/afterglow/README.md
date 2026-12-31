# Reproduce the display development screen

See the [design](plan.md), [initial competitors](pooled.md),
[practice](practice.md), [first revision](revision.md),
[correction](correction.md), [second revision](survival.md),
[supplement](supplement.md) and [decision](decision.md).

Use Bash in the evidence directory with Python 3.12.14,
NumPy 2.5.4 and GCC 14 on Linux x86-64. The trial used
four shared cores and a 32 GiB host limit. Each process
used one numerical thread. Individual release limits are
in the design. Set the environment before building or
testing. The native builds are setup outside each fit.
Lowering a graph and fitting its head count inside it.

```sh
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
p=work/.cache/afterglow
mkdir -p "$p"
export AFTERGLOW_PROOF="$PWD/$p/proof.so"
for name in pool local walk snapshots
do
  g++ -O3 -std=c++17 -fPIC -shared afterglow/$name.cpp -o "$p/$name.so"
done
g++ -O3 -std=c++17 -march=native -fPIC -shared afterglow/review/rival.cpp -o "$p/rival.so"
g++ -O3 -std=c++17 -march=native -ffp-contract=off -fPIC -shared afterglow/review/alt.cpp -o "$p/alt.so"
g++ -O3 -std=c++17 -fPIC -shared afterglow/review/practice_sim.cpp -o "$p/practice_read.so"
g++ -O3 -std=c++17 -march=native -ffp-contract=off -fPIC -shared afterglow/review/walk_proof.cpp -o "$AFTERGLOW_PROOF"
g++ -O3 -std=c++17 -march=native -ffp-contract=off -fPIC -shared afterglow/review/retained_local.cpp -o "$p/retained_local.so"
python -B -m afterglow.service_alt
python -B -m unittest afterglow/test_*.py afterglow/review/test_*.py
python -B -m afterglow.results
python -B -m afterglow.diagnostics
```

The last two commands recompute summaries against immutable
gzip records. Details, limits and independent commands
are in the review notes on [exposure](review/afterglow_limits.md),
[reads](review/read_world.md), [deployment](review/read_deploy.md),
[proposal training](review/practice_check.md), [edits](review/read_pairs.md),
[walks](review/walk_proof.md), [survival training](review/retained_check.md)
[retained programs](review/read_terminal.md) and [supplemental comparisons](review/check_extra.md).
Hash checks depend on the recorded floating-point environment.

## Generation order

The trainer reconstructs local statistics and receipts
from the public experiment, using recorded bills on replay.
No weights are in Git. The unit writer checks existing
archives and reuses completed units. In a clean checkout
run both training commands before the independent rank
and service checks. For a new timed run use an isolated
source-only copy without the generated stage archives
or local checkpoints. New bills will differ. Do not
overwrite an archived result.

```sh
buyers=(plain cover single active rival)
python -B -m afterglow.exposure
python -B -m afterglow.buy "${buyers[@]}"
for m in fit challenge alternative
do
  python -B -m afterglow.$m "${buyers[@]}"
done
python -B -m afterglow.train 0 1 2 3 4 5 6 7
python -B -m afterglow.editor "${buyers[@]}"
python -B -m afterglow.walk "${buyers[@]}"
python -B -m afterglow.retrain 0 1 2 3 4 5 6 7
python -B -m afterglow.terminal "${buyers[@]}"
for stage in base challenge alt edit walk last
do
  python -B -m afterglow.grade "$stage" "${buyers[@]}"
done
python -B -m afterglow.reach "${buyers[@]}"
for m in late cuts reuse service service_anchors results diagnostics
do
  python -B -m afterglow.$m
done
```

The service run divided the 40 units between two disjoint
workers before final assembly. Running the serial entry
point has the same case order. Rebuilding and verifying
the 80 intermediate starts took another 16.434 CPU seconds.
No original service bill was changed.
