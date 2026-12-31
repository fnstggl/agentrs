# Reconstruct the paired intervention

Start in evidence with the same versions as the [pilot](reproduce.md)
plus PyTorch 2.15.0 CPU. Use one numerical thread per process. The
public files hold the observations, scientific records, parameter
digests and timing receipts. Weights are built locally.

```sh
set -eo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d="$(mktemp -d)"
export INTERVAL_COST_LIB="$d/cost.so" INTERVAL_DISTANCE_LIB="$d/distance.so"
g++ -std=c++17 -O3 -march=native -shared -fPIC intervals/alternatives.cpp -o "$INTERVAL_COST_LIB"
g++ -std=c++17 -O3 -march=native -shared -fPIC intervals/distance.cpp -o "$INTERVAL_DISTANCE_LIB"
python -m intervals.archive unpack "$d/raw"
python -m intervals.paired_archive unpack practice "$d/raw"
python -m intervals.paired_archive unpack choices "$d/raw"
python -m intervals.distances unpack "$d/raw/distance"
python -m intervals.paired_report "$d/raw" | cmp - intervals/paired_report.json
python -m unittest intervals.test_lessons intervals.test_credit intervals.test_paired intervals.test_distance \
    intervals.review.test_lesson_check intervals.review.test_joint_check intervals.review.test_paired_check
python -m intervals.review.lesson_check "$d/raw/lessons" | cmp - intervals/review/lesson_check.json
python -m intervals.review.joint_check "$d/raw" | cmp - intervals/review/joint_check.json
python -m intervals.distance "$d/raw" "$d/result"
python -m intervals.distances match "$d/result"
python -m unittest intervals.review.test_distance_check
python -m intervals.review.distance_check "$d/raw" "$d/raw/distance" | cmp - intervals/review/distance_check.json
```

The following fresh replay uses the archived first-hand replies.
Rebuilding practice instead uses two additional commands in place
of the link to lessons. Both require the cost kernel above.
The original live process stopped after step 50 and resumed from
the saved Adam state.

```sh
mkdir "$d/new"
ln -s "$d/raw/lessons" "$d/new/lessons"
# To reacquire, replace only the preceding link with these two commands.
# python -m intervals.lessons "$d/new/lessons" 0 500
# python -m intervals.lessons "$d/new/lessons"
ln -s "$d/raw/fit" "$d/new/fit"
python -m intervals.learn "$d/new" live 50
for mode in live parity blind separate shuffled; do
    python -m intervals.learn "$d/new" "$mode"
done
python -m intervals.paired_archive match practice "$d/new"
python -m intervals.review.paired_check "$d/raw" "$d/new" | cmp - intervals/review/paired_check.json
for buyer in active fixed dense; do
    for phase in pick replay grade16 grade32; do
        python -m intervals.paired "$d/new" "$phase" "$buyer"
    done
done
python -m intervals.paired_archive match choices "$d/new"
```

The replay compares computed values and signatures. Computing
them again has its own resource bill. The published comparison
uses the recorded bill and the original grade records.
