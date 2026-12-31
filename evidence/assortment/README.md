# Aggregate choice development

Read the [decision](decision.md), [source](plan.md) and
[search contract](screen.md). Run from the evidence directory
with Python 3.12.14, NumPy 2.5.4 and GCC 14.2 on x86-64.
Native shuffling and exact floating point replay depend on
the compiler, CPU and numerical libraries. Omit locally
compiled objects and optimizer states from version control.

## Read back the records

```sh
set -e
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=work/.cache/assortment
r=assortment/review
mkdir -p "$d"
for name in choice fast
do
  g++ -std=c++17 -O3 -march=native -fPIC -shared "assortment/$name.cpp" -o "$d/$name.so"
done
g++ -std=c++17 -O3 -mpopcnt -fPIC -shared assortment/covers.cpp -o "$d/covers.so"
g++ -std=c++17 -O3 -mpopcnt -fPIC -shared "$r/rival.cpp" -o "$d/rival.so"
g++ -std=c++17 -O3 -mpopcnt -fPIC -shared "$r/rival_probe.cpp" -o "$d/probe.so"
g++ -std=c++17 -O3 -fPIC -shared "$r/adjacent.cpp" -o "$d/adjacent.so"
for name in random scan masks
do
  g++ -std=c++17 -O3 -shared -fPIC "$r/read_$name.cpp" -o "$d/read_$name.so"
done
export ASSORTMENT_READ_RANDOM="$d/read_random.so" ASSORTMENT_READ_SCAN="$d/read_scan.so"
export ASSORTMENT_READ_MASKS="$d/read_masks.so"
python -B -m unittest assortment.test_source assortment.test_learn $(find assortment/review -name 'test*.py' |sed 's/\.py$//;s/\//./g'|sort)
python -B -m assortment.results
python -B -m assortment.diagnostics
python -B -m assortment.startup proposal condition joint | cmp - assortment/sensitivity.json
```

On a checkout with published training receipts but no local
optimizer state, run the following before readers requiring
parameters. The first command reconstructs each private checkpoint
from public practice histories and checks the original update and
validation trajectory. A restart reuses already verified chunks.
The second independently recomputes all updates in memory.

```sh
python -B -m assortment.restore
python -B -m assortment.review.read_distribution | cmp - "$r/read_distribution.json"
```

The independent reconstructions document exactly which parts they
repeat. See [the simulator and grades](review/read.md), [adaptive
search](review/read_rival.md), [proposals](review/read_proposal.md),
[coverage](review/read_bank.md), [conditional updates](review/read_conditional.md),
[shared banks](review/read_nominees.md), [selection](review/choose_profiles.md),
[service](review/replay_service.md), [late evidence](review/read_delay.md),
[transfer](review/read_reuse.md) and [guard](review/read_guard.md).
Keep the temporary joint bank local. The two reader programs that
use it reconstruct different parts of the nomination decision.

## Producer order

Use a separate empty output tree for new measurements with the
same source files, dependencies and compiler commands above.
Existing complete archives are reused. Unit checkpoints are
written once and checked on continuation. For a new training
run without published receipts use practice_port and train below.
Do not mix new timings into archived receipts. Tables include
timings and hashes of input files, so compare functional
predictions separately when measuring again.

```sh
buyers="plain pairs wide breadth rival"
python -B -m assortment.buy $buyers
python -B -m assortment.fit base $buyers
python -B -m assortment.grade base $buyers
python -B -m assortment.fit flow breadth
python -B -m assortment.grade flow breadth
python -B -m assortment.challenge $buyers
python -B -m assortment.grade challenge $buyers
python -B -m assortment.practice_port 0 1 2 3 4 5 6 7
python -B -m assortment.train 0 1 2 3 4 5 6 7
for s in proposal condition joint
do
  python -B -m "assortment.$s" $buyers
  python -B -m assortment.grade "$s" $buyers
done
python -B -m assortment.coverage $buyers
python -B -m assortment.service
python -B -m assortment.results
python -B -m assortment.startup proposal condition joint
python -B -m assortment.reserve
python -B -m assortment.late
python -B -m assortment.reuse
python -B -m assortment.guard
python -B -m assortment.diagnostics
```
