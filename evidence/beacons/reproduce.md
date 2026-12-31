# Indicator reproduction

Use the evidence directory, Python 3.12.14, NumPy 2.5.4 and
GNU C++ 14.2. The reference run used shared AMD EPYC 9V74
hardware with a four-core quota and 32 GiB.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p work/.cache/beacons
g++ -std=c++17 -O3 -march=native -ffp-contract=off -shared -fPIC beacons/review/rival.cpp -o work/.cache/beacons/rival.so
g++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC beacons/review/ring_online.cpp -o work/.cache/beacons/online.so
BEACON_ONLINE=work/.cache/beacons/online.so python -B -m unittest beacons.test_source beacons.test_solver beacons.review.read_test beacons.review.test_rival beacons.review.test_beacon_math work.test_route work.test_regression
python -B -m beacons.results
python -B -m beacons.review.read_summary | cmp - beacons/review/read_summary.json
```

See the [independent campaign reader](review/read.md) for
all six checks including membership, likelihoods, installation
of every forecast and the selected Active purchase utilities.
The rejected proposals were stored as digests. Their rankings,
real historical timing and process isolation were outside
the independent reconstruction. See the [second mathematical
analysis](review/beacon_limits.md) for the limits of a fixed
ring commitment and the extra public evidence available in a
fresh script. These are development checks without outside
approval.

## New timings

Use a clean source copy with empty output directories. Keep
that copy and its per-case checkpoints to resume after a
stop. The consolidated replay can vary in time. The original
base purchases were staged separately from Active.

```sh
dest=$(mktemp -d)
git archive HEAD -- '*.py' 'beacons/review/*.cpp' roadmap.json TICKETS.md | tar -x -C "$dest"
cd "$dest"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p work/.cache/beacons
g++ -std=c++17 -O3 -march=native -ffp-contract=off -shared -fPIC beacons/review/rival.cpp -o work/.cache/beacons/rival.so
python -B -m beacons.buy plain sweep active
python -B -m beacons.fit base plain sweep active
python -B -m beacons.grade base plain sweep active
python -B -m beacons.fit challenge plain sweep active
python -B -m beacons.grade challenge plain sweep active
python -B -m beacons.service fit
python -B -m beacons.service grade
python -B -m beacons.results
```
