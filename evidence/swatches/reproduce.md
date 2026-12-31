# Swatch evidence

From the evidence directory, use Python 3.12.14, NumPy 2.5.4 and
GNU C++ 14.2. On the measured CPU host (AMD EPYC 9V74) the shared
limits were four cores and 32 GiB. Each process below uses one
numerical thread. The only compiled code used by the optimizer is
built locally. Do not install a shared object from the records.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p work/.cache/swatches
g++ -std=c++17 -O3 -march=native -ffp-contract=off -shared -fPIC swatches/search.cpp -o work/.cache/swatches/search.so
python -B -m unittest swatches.test_source swatches.test_solver swatches.review.test_rival swatches.review.read_test swatches.review.test_frames work.test_route work.test_regression
python -B -m swatches.results
for f in read_summary read_service read_bound read_deploy
do
  python -B -m swatches.review.$f | cmp - swatches/review/$f.json
done
```

The [reader](review/read.md) checks the public histories, outcomes,
commitments, surviving assignments, native terminal losses, graph
execution, fresh heads, service state, cost calculations and paired
effects. Its scope excludes the native intermediate draws, actual
commit times, process boundaries and independent clock verification.
See the separate [counting argument](review/frame_limits.md) for
synthetic tests and the [conventional solver](review/rival.md) for
the constructive guarantee. None of the internal checks is an
outside approval.

## New execution

For a fresh timed run use a separate empty output tree, preserving
all existing evidence. The commands below include a source-only
copy of the relevant packages and the common release code. They
start in the evidence directory. Leave that temporary tree intact
to resume an interruption. Use the same working directory on
resume, beginning with the stage commands. Files and per-case
checkpoints are write-once. Repeating a completed stage reads
the archive. Runtime readings vary, and may change deadline
decisions on other machines.

```sh
dest=$(mktemp -d)
git archive HEAD -- '*.py' 'swatches/search.cpp' roadmap.json TICKETS.md | tar -x -C "$dest"
cd "$dest"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p work/.cache/swatches
g++ -std=c++17 -O3 -march=native -ffp-contract=off -shared -fPIC swatches/search.cpp -o work/.cache/swatches/search.so
python -B -m swatches.buy plain deck star spread chain balanced active
python -B -m swatches.fit plain deck star spread chain balanced active
python -B -m swatches.grade fit plain deck star spread chain balanced active
python -B -m swatches.service fit
python -B -m swatches.service grade
python -B -m swatches.results
```

The measured run staged Star, Spread, Active and Balanced separately
as specified in the plans. This consolidated replay keeps their
respective seeds, conditions and observations. The measured and
replicated CPU and wall fields are descriptive. Avoid summing
overlapping costs such as the complete judging process and the
head and execution inside it.
