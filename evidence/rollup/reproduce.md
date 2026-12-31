# Reproducing the log development work

Run in evidence/ with a compatible Python including NumPy and CPU PyTorch.
The recorded environment used Python 3.12.14, NumPy 2.5.4, PyTorch
2.15.0+cpu and SQLite 3.53.1. Four shared CPU cores and 32 GiB
available memory. Each numerical library used one thread per process.
No remote training, teachers, or downloaded models. All records here
come from the simulated public development devices.

## Check the recorded measurements

Use an empty directory for unpacking. The small indexes bind the raw
records as well as the individual compressed chunks. Only paths on
the fixed lists are written. Training checkpoints are local and
can be regenerated from the practice data. The practice and pilot
readers have separate implementations and documented limits.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
mkdir -p rollup/.cache
a=$(mktemp -d rollup/.cache/audit.XXXXXX)
python -m rollup.visibility | cmp - rollup/visibility.json
python -m rollup.visibility_check rollup/visibility.json | cmp - rollup/visibility_check.json
python -m rollup.archive unpack "$a"
python -m rollup.review.rollup_check "$a" | cmp - rollup/review/rollup_check.json
python -m rollup.experience unpack experience "$a"
python -m rollup.practice_check "$a/practice" | cmp - rollup/practice_check.json
python -m rollup.review.train_check "$a" | cmp - rollup/review/train_check.json
python -m rollup.structure | cmp - rollup/structure.json
```

## Recompute on a separate path

```sh
d=$(mktemp -d rollup/.cache/repeat.XXXXXX)
export ROLLUP_SEARCH_LIB="$PWD/$d/libsearch.so" ROLLUP_SEED_LIB="$PWD/$d/libseeded.so"
g++ -std=c++17 -O3 -march=native -fPIC -shared rollup/search.cpp -o "$ROLLUP_SEARCH_LIB"
g++ -std=c++17 -O3 -march=native -fPIC -shared rollup/seeded.cpp -o "$ROLLUP_SEED_LIB"
python -m unittest rollup.test_source rollup.test_compiler rollup.test_trial \
    rollup.test_search rollup.test_seeded rollup.test_practice rollup.test_induce \
    rollup.test_write rollup.test_structure rollup.test_practice_check \
    rollup.review.test_rollup_check rollup.review.test_train_check
for b in active dense paired
do
    python -m rollup.trial "$d" "$b"
    python -m rollup.union "$d" "$b"
done
python -m rollup.trial "$d" extended
python -m rollup.archive match "$d"
python -m rollup.practice "$d/practice" 0 2
python -m rollup.practice "$d/practice" 0 167
python -m rollup.practice "$d/practice" 167 334
python -m rollup.practice "$d/practice" 334 500
python -m rollup.practice "$d/practice"
python -m rollup.train "$d" live 5
for mode in live parity single shifted
do
    python -m rollup.train "$d" "$mode"
done
python -m rollup.experience match experience "$d"
for b in active dense paired
do
    python -m rollup.writer "$d" "$b"
done
```

The first two practice blocks are present when the first shard starts.
The initial 100 attempted investigations are present when live training
resumes. The extra index constructions are billed separately. Original
execution used parallel workers on disjoint shards, methods and buyers.
Rerunning a buyer skips existing lock files and completes missing grades.
Use a fresh path for any new version. Matching ignores measured resource
fields. Readers that include historical timing sums or hashes must run
against the extracted archive for byte comparison. CPU arithmetic and
floating-point digests can depend on library versions and hardware.

## Reconstruct assembly and service

In the shell above, `a` is the extracted pilot directory. A separate
`d` includes locally regenerated numerical snapshots. The [writer
reader](review/writer_check.md) gives a shorter way to recover just the
required snapshots from archived practice. The operational reader
compares the recorded selection charges, so use the original archive.

```sh
python -m rollup.experience unpack assembly "$a"
python -m rollup.experience match assembly "$d"
python -m rollup.summary "$a" | cmp - rollup/summary.json
python -m rollup.paired_effect "$a" | cmp - rollup/effects.json
python -m unittest rollup.review.test_writer_check rollup.test_service rollup.test_summary
python -m rollup.review.writer_check "$a" "$d" | cmp - rollup/review/writer_check.json
base64 -d rollup/service.xz.b64 | xz -d > "$a/service.json"
python -m rollup.service "$a" "$a/new-service.json"
```

A new service run measures its own times. The decision is based on the
archived service. Regenerated writer predictions and numerical scores
are deterministic in the recorded environment.
