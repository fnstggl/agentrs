# Pallet experiments

[Decision](decision.md) · [Prior and split](plan.md) ·
[Initial screen](screen.md) · [General solver](pooled.md) ·
[Additional comparison](extension.md)

Use Python 3.12.14, NumPy 2.5.4, GCC 14.2 and x86-64 with
the same standard library for exact replays. From evidence
with assertions enabled, run

```sh
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p work/.cache/pallet && g++ -std=c++17 -O3 -Wall -Wextra -march=native -fPIC -shared pallet/frontier.cpp -o work/.cache/pallet/frontier.so
g++ -std=c++17 -O3 -march=native -fPIC -shared pallet/review/rival.cpp -o work/.cache/pallet/rival.so
export PALLET_POOL_CHECK="$PWD/work/.cache/pallet/check.so"
g++ -O3 -march=native -fPIC -shared -std=c++17 pallet/review/pool_check.cpp -o "$PALLET_POOL_CHECK"
python -B -m pallet.results
python -B -m unittest pallet.test_source pallet.test_search pallet.test_active pallet.test_release pallet.review.test_profile_limit pallet.review.test_read pallet.review.test_rival pallet.review.test_read_deploy pallet.review.test_extension_check
```

## Review

The [physical checks](review/read_world.md) and [formal
limits](review/profile_limit.md) cover calibration, delayed
keys, coupled edits and ambiguous instances. The [independent
inverse](review/rival.md) includes separate stress fixtures.
[Deployment checks](review/read_deploy.md) independently
rebuild the six schedules' public observations and the
graph scores, including the fallback charges.
[Supplemental checks](review/extension_check.md) cover every
later release using the native proposals. These readers
describe replay commands and remaining limitations.

The separate search reader used one group for its original
audit. Applying that program to the eight groups reproduced
18,432 retained visits and all 760 Active choices, including
14,736 proposal visits. This additional internal run cost
68.75 CPU seconds. Check with

```sh
python -B -m pallet.review.read_pool --all | cmp - pallet/review/read_pool_all.json
```

## New measurements

Published archives are checkpoints. The summary command
recomputes and compares its outputs. For independent timing
work use a separate output copy with no previous experiment
archives or cached units. Keep the same folder structure and
compile there. Run

```sh
buyers="plain cover gauge active rival bridge"
python -B -m pallet.buy $buyers
python -B -m pallet.fit $buyers
python -B -m pallet.grade base $buyers
python -B -m pallet.challenge $buyers
python -B -m pallet.grade challenge $buyers
python -B -m pallet.reserve service late
python -B -m pallet.reuse
python -B -m pallet.results
```

Each producer restarts from complete units. The tests
include stopping after two units, continuing and comparing
compressed bytes with an uninterrupted run. Timing fields,
memory and file digests can vary across measurements.
The archived intervals are descriptive development checks.
No external verification or approval is implied.
