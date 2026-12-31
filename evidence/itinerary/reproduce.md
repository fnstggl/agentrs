# Reproducing the traversal measurements

Run in the evidence directory on one CPU thread. Original
environment Python 3.12.14, NumPy 2.5.4, g++ 14.2, AMD EPYC
9V74. Instance quota four cores, 32 GiB. No extra spending.
Existing unit archives are immutable. The first block checks
enough of the compiled paths to replay the scored archives.
The readers reconstruct observations and selections separately.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p work/.cache/itinerary
g++ -std=c++17 -O3 -march=native -fPIC -shared itinerary/walk.cpp -o work/.cache/itinerary/walk.so
g++ -std=c++17 -O3 -fPIC -shared itinerary/review/join.cpp -o work/.cache/itinerary/join.so
python -B -m unittest itinerary.test_source itinerary.review.test_join itinerary.review.test_walk
python -B -m itinerary.failure | cmp - itinerary/failure.json
python -B -m itinerary.results
```

To regenerate with new timings, create an isolated copy
containing the code and supporting modules but no measured
archives. In the same shell as the above, start from the
evidence directory. The shared route module supplies a new
cache root in the copy.

```sh
set -e
original=$PWD
scratch=$(mktemp -d)
export PYTHONPATH="$original:${PYTHONPATH:-}"
mkdir -p "$scratch/itinerary" "$scratch/work/.cache/itinerary"
cp itinerary/*.py itinerary/*.cpp "$scratch/itinerary/"
cp -R itinerary/review "$scratch/itinerary/"
cp work/route.py "$scratch/work/"
cp work/.cache/itinerary/walk.so work/.cache/itinerary/join.so "$scratch/work/.cache/itinerary/"
cd "$scratch"
schedules='plain permute isolate'
python -B -m itinerary.buy $schedules
python -B -m itinerary.fit base $schedules
python -B -m itinerary.grade base $schedules
python -B -m itinerary.expanded $schedules
python -B -m itinerary.grade expanded $schedules
python -B -m itinerary.fit challenge isolate
python -B -m itinerary.grade challenge isolate
python -B -m itinerary.middle
python -B -m itinerary.service
python -B -m itinerary.failure | cmp - "$original/itinerary/failure.json"
python -B -m itinerary.results
```

See the separate [counting certificate](review/walk_math.md)
and [join checks](review/join.md). Record membership, all
candidate likelihood ties, ambiguity, costs and limitations
remain distinct from external verification.
